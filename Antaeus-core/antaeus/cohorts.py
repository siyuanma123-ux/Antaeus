"""Cohort logic (Methods, pp. 20–22; Supplementary Section 1)."""
from collections import Counter, defaultdict
from datetime import date
from math import isfinite
from numbers import Real

CUTOFFS = ('2023-06-01', '2024-12-31')
PAIR = {'IH': 180, 'TP': 120, 'XL': 60}
PARENTS = {x+'_HUMAN' for x in 'AMFR CBPA2 DNJA1 EPHB2 NKX31 PKN1 SRBS1 UBE4B UBR5'.split()}
HELD_OUT = {'DEER', 'FRET', 'PRESS', 'XTAL'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique(rows, key):
    result = {}
    for row in rows:
        k = key(row)
        require(k not in result, f'Duplicate identifier {k}')
        result[k] = row
    return result


def identity(value):
    require(isinstance(value,Real) and not isinstance(value,bool) and 0 <= value <= 1,
            'Use fractional identity in [0,1]')
    return value


def eligible_ih(max_identity, cath, pfam, training_cath, training_pfam):
    require(cath and pfam and training_cath and training_pfam, 'Missing family assignments')
    return (identity(max_identity) < .30 and set(cath).isdisjoint(training_cath)
            and set(pfam).isdisjoint(training_pfam))


def eligible_public(max_identity, parent=None, max_identity_at_80pct_coverage=None):
    allowed = identity(max_identity) <= .30
    if parent is not None:
        require(isinstance(parent,str) and parent in PARENTS and max_identity_at_80pct_coverage is not None,
                'Check mutation parent and full-domain coverage')
        allowed &= identity(max_identity_at_80pct_coverage) < .30
    return allowed


def tp_cohort(passed_homology_filter):
    require(type(passed_homology_filter) is bool, 'Missing homology decision')
    return 'TP' if passed_homology_filter else 'TP-H'


def eligible_xl(replicates):
    """Require independent replicates along at least one common provenance field."""
    if not isinstance(replicates,(list,tuple)) or len(replicates)<2:
        return False
    groups = {name:set() for name in ('lab','instrument','beamline')}
    for rep in replicates:
        if not isinstance(rep,dict):
            return False
        for name,labels in groups.items():
            value = rep.get(name)
            if value is None:
                continue
            if type(value) not in (str,int):
                return False
            label = ' '.join(str(value).split()).casefold()
            if label not in ('','unknown','n/a','na','none','null','-'):
                labels.add(label)
    return any(len(labels)>=2 for labels in groups.values())


def _register_cohort(registry,key,digest,split):
    """A frozen evaluation roster assigns each system and sequence to one cohort."""
    if split not in ('IH','TP','TP-H','XL'):
        return
    for tag in (('id',key),('sequence',digest.lower())):
        previous = registry.setdefault(tag,split)
        require(previous==split,
                f'{key}: conflicting {previous} and {split} labels for the same {tag[0]}')


def exclusions(chain, conditions, shiftx_training, sparta_training):
    missing = [k for k in ('T', 'pH', 'I') if conditions.get(k) is None
               or not isfinite(conditions[k])]
    if chain in shiftx_training or chain in sparta_training:
        missing.append('scorer_training_overlap')
    return missing


def family_split(records, train_families, test_families):
    """Use fixed family membership, keeping all observations of a family together."""
    train, test = set(train_families), set(test_families)
    require(train and test and train.isdisjoint(test), 'Invalid family partition')
    require(set(records.values()) == train | test, 'Unmatched family assignment')
    return {k: 'train' if f in train else 'test' for k, f in records.items()}


def _labels(row,field):
    labels = row.get(field,[])
    require(isinstance(labels,list) and all(
        (type(x) is int or (isinstance(x,str) and x and x.strip()==x))
        for x in labels),f"{row['id']}: invalid {field} group identifiers")
    return frozenset(str(x) for x in labels)


def _family_counts(source,assignments,ratio):
    """Count unique families once, regardless of the number of sites or conditions."""
    train,held = assignments
    require(train and held and train.isdisjoint(held),
            f'{source}: expected non-overlapping training and held-out families')
    total = len(train)+len(held)
    # Accept either nearest integer for an odd number of equally divided families.
    percent = round(100*ratio)
    require(abs(100*len(train)-percent*total)<=50,
            f'{source}: {len(train)}/{total} training families, expected nearest to {percent}%')
    return dict(train=len(train),held_out=len(held))


def validate_partitions(records,ratios,*,paper):
    """Validate frozen assignments before sampling or applying modality exclusions."""
    records = list(records)
    annotations = {'cath':defaultdict(set),'pfam':defaultdict(set)}
    train_ids = set()
    family_side,by_system = {},{}
    partitions = defaultdict(lambda: (set(),set()))
    cohorts = Counter()
    membership = {}
    for r in records:
        key,split = r['id'],r['split']
        require(split in ('train','IH','TP','TP-H','XL','public','test'),'Unknown split')
        cohorts[split] += 1
        training = split=='train'
        if training:
            train_ids.add(key)
            for field,index in annotations.items():
                index[key].update(_labels(r,field))
        else:
            digest = r.get('sequence_sha256')
            require(isinstance(digest,str) and len(digest)==64 and
                    all(c in '0123456789abcdefABCDEF' for c in digest),'Held-out sequence digest')
            if split in ('TP','TP-H'):
                decision = r.get('homology_pass')
                require(type(decision) is bool,f'Held-out {key}: missing boolean homology_pass')
                expected = tp_cohort(decision)
                require(split==expected,f'{key}: homology_pass requires {expected}, got {split}')
            elif split=='XL':
                require(eligible_xl(r.get('replicates')),
                        f'{key}: XL requires two distinct labs, instruments or beamlines')
            elif split=='public':
                require(eligible_public(r.get('identity'),r.get('parent'),r.get('identity80')),
                        f'{key}: public identity must be at most 30% and parent identity80 below 30%')
            _register_cohort(membership,key,digest,split)

        labels = _labels(r,'family')
        for label in labels:
            require(family_side.setdefault(label,training)==training,
                    f'Family overlap across training and evaluation: {label}')
        source = r.get('source')
        if source not in ratios:
            continue
        # External benchmarks do not change the field-supervision denominator.
        stage = r.get('stage',1 if split=='test' else None)
        if stage!=1:
            continue
        require(labels,f'{source}: missing family assignment for {key}')
        require(by_system.setdefault((source,key),labels)==labels,
                f'{source}: conflicting families for {key}')
        partitions[source][0 if training else 1].update(labels)

    if paper:
        require(cohorts['IH'] and cohorts['TP'],'Paper manifest requires IH and TP screening records')
        require(set(partitions)==set(ratios),'Missing stage 1 family partitions')
    if cohorts['IH']:
        for field,index in annotations.items():
            missing = [key for key in train_ids if not index[key]]
            require(not missing,f'IH: missing training {field} assignments for {missing[:3]}')
        cath = set().union(*annotations['cath'].values())
        pfam = set().union(*annotations['pfam'].values())
        for r in records:
            if r['split']!='IH':
                continue
            value = r.get('identity')
            require(type(value) in (int,float) and 0<=value<=1,
                    f"{r['id']}: IH requires fractional maximum identity")
            require(eligible_ih(value,_labels(r,'cath'),_labels(r,'pfam'),cath,pfam),
                    f"{r['id']}: IH requires identity below 30% and disjoint CATH and Pfam groups")
    return {source:_family_counts(source,sides,ratios[source])
            for source,sides in partitions.items()}


def roster(rows):
    atlas = unique(rows, lambda r: r[0])
    require(len(atlas) == len({r[7] for r in rows}) == 1400, 'ATLAS chain or sequence count')
    for r in rows:
        require(r[9] in range(1, 6) and r[10] == int(r[11] in PAIR)
                and (r[10] or r[11] is None), f'Invalid roster row {r[0]}')
        require(r[14] == int(r[11] == 'TP') and r[15] == int(r[11] == 'XL'), 'Arm assignment')
        date.fromisoformat(r[8])
    groups = {k: r[11] for k, r in atlas.items() if r[10]}
    require(Counter(groups.values()) == PAIR, 'PAIR cohort sizes')
    return atlas, groups


def cutoff_train(atlas, cutoff):
    """E2 only. Membership follows public release on or before the cut-off."""
    require(cutoff in CUTOFFS, 'Unexpected E2 cut-off')
    return {k: (r[8], r[7]) for k, r in atlas.items()
            if r[11] not in ('TP', 'XL') and r[8] <= cutoff}


def screen(candidates, training, shiftx_training, sparta_training):
    """Screen one task. Candidate pools are fixed before scoring."""
    training = list(training)
    known = unique(training,lambda r:r['id'])
    sequences = {r['sha256'] for r in training}
    cath = {family for r in training for family in r['cath']}
    pfam = {family for r in training for family in r['pfam']}
    selected, removed, membership = {}, {}, {}
    for key,r in unique(candidates,lambda r:r['id']).items():
        pool = r['pool']
        require(pool in ('IH','TP','XL','public'), 'Unknown candidate pool')
        reasons = exclusions(key,r,shiftx_training,sparta_training)
        if key in known or r['sha256'] in sequences:
            reasons.append('training_overlap')
        if pool=='IH' and not eligible_ih(r['identity'],r['cath'],r['pfam'],cath,pfam):
            reasons.append('sequence_or_family')
        if pool=='public' and not eligible_public(r.get('identity'),r.get('parent'),r.get('identity80')):
            reasons.append('sequence')
        if pool=='XL' and not eligible_xl(r.get('replicates')):
            reasons.append('independent_replicates')
        if reasons:
            removed[key] = reasons
        else:
            selected[key] = tp_cohort(r['homology_pass']) if pool=='TP' else pool
            _register_cohort(membership,key,r['sha256'],selected[key])
    return selected, removed
