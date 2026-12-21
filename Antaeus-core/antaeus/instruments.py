"""Instrument parameters live outside the protein model. Stage 2 is the only fit stage."""
import math
import torch
from torch import nn
from .cohorts import require

SHIFT_COUNTS = {'CS-NMR':6,'CS-SC':8}


def nucleus(op):
    kind = op['type']
    index = op.get('nucleus')
    require(type(index) is int and 0<=index<SHIFT_COUNTS[kind],
            'Supply the zero-based nucleus slot within the shift family')
    require(op.get('element') in (('H','C','N') if kind=='CS-NMR' else ('H','C')),
            'Supply the nucleus element')
    return index+(6 if kind=='CS-SC' else 0)


def noise_floor(op,target,floor):
    kind = op['type']
    require(math.isfinite(floor) and floor>0,'Positive measurement floor')
    if kind in SHIFT_COUNTS:
        nucleus(op)
        limits = (.10,.50) if kind=='CS-NMR' else (.15,.80)
        return max(floor,limits[int(op['element']!='H')])
    if kind=='SAXS':
        return (.02*target.abs()).clamp_min(floor)
    limits = {'S2':.02,'PRE':2.,'NOE':.5,'RDC':1.,'JCOUP':.4}
    if kind=='HDX' and 'seconds' not in op:
        limits[kind] = .2
    if kind=='stability' and 'bracket' not in op and 'baseline' not in op:
        limits[kind] = .3
    return max(floor,limits.get(kind,0.))


def profile_curve(pred,observed,sigma):
    """Weighted least squares for the scale and constant background in Eq. 25."""
    require(pred.ndim==1 and len(pred)>2 and observed.shape==pred.shape and (sigma>0).all(),
            'SAXS profile needs at least three points with positive errors')
    weight = sigma.double().pow(-2)
    weight = weight/weight.sum()
    x,y = pred.double(),observed.double()
    dx,dy = x-weight@x,y-weight@y
    denom = weight@dx.square()
    require(denom>0,'Constant SAXS profile')
    return ((weight@(dx*dy))/denom*dx+weight@y).to(pred)


class Instruments(nn.Module):
    """Physical parameters are expressed as deviations from supplied instrument settings.

    The manuscript profile follows Methods and Supplementary Section 2.
    The table16 profile uses the technical specification's 39 scalar parameters.
    """
    def __init__(self,profile='manuscript',media=()):
        super().__init__()
        require(profile in ('manuscript','table16'),'Instrument specification')
        self.profile = profile
        self.media = tuple(media)
        require(len(self.media)==len(set(self.media)) and all(isinstance(m,str) and m for m in media),
                'Unique alignment medium names')
        def zeros(*shape):
            return nn.Parameter(torch.zeros(shape))
        self.shift_offset = zeros(14)
        self.shift_logscale = zeros(14)
        self.hydration = zeros()
        self.label_logwidth = zeros()
        self.defocus_A = zeros()
        if media:
            self.register_buffer('rdc_base',torch.zeros(len(media),5))
        if profile=='manuscript':
            self.buffer_fraction = zeros()
            self.hdx_log_rate = zeros()
            self.melt_slopes = zeros(2)
            self.em_log_snr = zeros()
            if media:
                self.rdc_delta = zeros(len(media),5)
        else:
            self.log_r0 = zeros()
            self.hdx_log_beta = zeros(2)
            self.log_tau = zeros()
            self.karplus_delta = zeros(3)
            self.b_delta = zeros()
            require(sum(p.numel() for p in self.parameters())==39,'Table 16 layout')

    @classmethod
    def restore(cls,state,device):
        model = cls(**state['instrument_config']).to(device)
        model.load_state_dict(state['instrument'],strict=True)
        return model.requires_grad_(False).eval()

    def penalty(self):
        return sum(p.square().mean() for p in self.parameters())

    def check(self,op):
        kind = op['type']
        if kind in SHIFT_COUNTS:
            nucleus(op)
        elif kind=='SAXS':
            require('shell_form' in op and ('buffer' if self.profile=='manuscript' else 'excluded_form') in op,
                    'SAXS requires unit shell form factors and buffer or excluded-volume data')
        elif kind=='EM-HET':
            require(op.get('wavelength_A',0)>0 and 'ctf_quadrature' in op,
                    'Defocus calibration requires electron wavelength and quadrature CTF')
        elif kind=='PRE':
            require('label' in op and len(op['label']['offsets'])>1,'PRE requires a nontrivial label cloud')
        elif kind=='RDC':
            require(op.get('medium') in self.media or 'tensor' in op,'Unknown RDC alignment medium')
        elif kind=='HDX' and self.profile=='manuscript':
            require('intrinsic_rate' in op and 'seconds' in op,'Rate calibration requires timed HDX')
        elif kind=='stability' and 'baseline' in op:
            require('bracket' not in op and len(op['baseline'])==2 and 'baseline_T' in op,
                    'Melting signal requires two baseline intercepts and a reference temperature')

    def forward(self,op):
        """Configure one physical operator before ensemble reduction."""
        self.check(op)
        item = dict(op)
        kind = item['type']
        main = self.profile=='manuscript'
        if kind in SHIFT_COUNTS:
            i = nucleus(item)
            item['scale'] = item.get('scale',1.)*self.shift_logscale[i].exp()
            item['offset'] = item.get('offset',0.)+self.shift_offset[i]
        elif kind=='SAXS':
            item['contrast'] = item.get('contrast',0.)+self.hydration
            if main:
                item['buffer_fraction'] = item.get('buffer_fraction',0.)+self.buffer_fraction
            else:
                item['radius_scale'] = self.log_r0.exp()
        elif kind=='HDX':
            if main:
                item['intrinsic_rate'] = item['intrinsic_rate']*self.hdx_log_rate.exp()
            else:
                item['beta_c'] = item.get('beta_c',.35)*self.hdx_log_beta[0].exp()
                item['beta_h'] = item.get('beta_h',2.)*self.hdx_log_beta[1].exp()
        elif kind=='PRE':
            item['width_scale'] = self.label_logwidth.exp()
            if not main:
                item['tau'] = item['tau']*self.log_tau.exp()
        elif kind=='RDC' and item.get('medium') in self.media:
            i = self.media.index(item['medium'])
            item['tensor'] = self.rdc_base[i]+(self.rdc_delta[i] if main else 0.)
        elif kind=='JCOUP' and not main:
            a,b,c,offset = item.get('coefficients',(6.98,-1.38,1.72,-math.pi/3))
            item['coefficients'] = (a+self.karplus_delta[0],b+self.karplus_delta[1],
                                    c+self.karplus_delta[2],offset)
        elif kind=='stability' and main and 'baseline' in item:
            item['slope_correction'] = self.melt_slopes
        elif kind=='EM-HET':
            item['defocus_delta'] = self.defocus_A
            if main:
                item['noise_scale'] = (-.5*self.em_log_snr).exp()
            else:
                item['B'] = item.get('B',0.)+self.b_delta
        return item
