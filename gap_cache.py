"""
JSON cache of proven QC gaps, with the version of every piggyback a proof relied on.

Every entry is one proven input: its key (the unlabelled id of the class representative, qc_gap_search), the
representative's structure (edges, classical and quantum facets, with the node labels of the stored
representative), the structures of the other members of its quantum equivalence class, the seed its certificate
ends at, the chain of transitions (trick name, params, source and target keys, the member the step was applied to
and the structure it produced) and the version of each trick that appears in the chain. When a piggyback is
corrected its version in `qc_gap_search.PIGGYBACK_VERSIONS` is bumped, and loading the cache drops exactly the
entries whose chain used that piggyback. The expensive stages of the search then run only on the inputs that are
neither cached nor proven by the cheap stage. `CACHE_FORMAT` changes when the layout of the entries changes; the file
also records whether its keys are quantum equivalence classes ('class', a search with a ClassIndex) or structures
('structure'), and `load(keyed_by=...)` drops a file of the other kind whole. Every entry carries the 'metagraph'
version, since with a class index the keys themselves rest on the metagraph rules.
"""
import json
from collections.abc import Mapping
import os
import stat
import tempfile
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from known_QC_gaps import SEEDS
import cardinality_fritz as CF
from qc_gap_search import GapReport, PIGGYBACK_VERSIONS, render_certificate

CACHE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cache', 'known_gaps.json')
CACHE_FORMAT = 2


def _plain(obj: Any) -> Any:
    """JSON-friendly copy of params (tuples become lists, numpy ints become ints)."""
    if isinstance(obj, (list, tuple)):
        return [_plain(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): _plain(v) for k, v in obj.items()}
    if hasattr(obj, 'item'):
        return obj.item()
    return obj


def id_key(gid: Tuple[int, ...]) -> str:
    return ",".join(str(int(x)) for x in gid)


def key_id(key: str) -> Tuple[int, ...]:
    return tuple(int(x) for x in key.split(","))


def structure_record(g) -> Dict[str, Any]:
    names = [str(v) for v in g.visible_nodes]
    return {
        'nodes': names,
        'edges': _plain(g.directed_structure_instance.edge_list),
        'classical_facets': _plain(sorted(sorted(f) for f in g.C_simplicial_complex_instance.simplicial_complex_as_sets)),
        'quantum_facets': _plain(sorted(sorted(f) for f in g.Q_simplicial_complex_instance.simplicial_complex_as_sets)),
    }


def _file_mode_for(path: str) -> int:
    """The permission bits a fresh write to `path` would carry: those of the existing file, else the default for
    a new file under the current umask (mkstemp creates its file readable by its owner alone)."""
    try:
        return stat.S_IMODE(os.stat(path).st_mode)
    except FileNotFoundError:
        umask = os.umask(0)
        os.umask(umask)
        return 0o666 & ~umask


class GapCache:
    def __init__(self, path: str = CACHE_PATH) -> None:
        self.path = path
        self.entries: Dict[str, Dict[str, Any]] = {}
        self.dropped: int = 0          # entries invalidated at load because a piggyback version changed
        self.keyed_by: Optional[str] = None   # 'class' or 'structure', fixed by the first report recorded or the file

    @classmethod
    def load(cls, path: str = CACHE_PATH, seeds: Optional[Iterable[str]] = None,
             keyed_by: Optional[str] = None, *, with_cardinality: bool = True) -> "GapCache":
        """Loads the entries whose piggyback versions all match `PIGGYBACK_VERSIONS` and, when `seeds` (names) is
        given, whose ultimate seed is still among them (a class with several seeds stays known while any of them
        is); the rest are counted in `dropped`. With `keyed_by` ('class' or 'structure'), a file whose keys are of
        the other kind is dropped whole, as is a file of another format."""
        cache = cls(path)
        cache.keyed_by = keyed_by
        if not os.path.exists(path):
            return cache
        with open(path) as f:
            data = json.load(f)
        entries = data.get('entries', {})
        if data.get('format') != CACHE_FORMAT or (keyed_by is not None and data.get('keyed_by') != keyed_by):
            cache.dropped = len(entries)
            return cache
        cache.keyed_by = data.get('keyed_by')
        seed_names = None if seeds is None else set(seeds)
        active = CF.active_witnesses(seeds if isinstance(seeds, Mapping) else SEEDS)
        metadata = {w.seed: _plain(dict(CF.certificate(w))) for w in active
                    if seed_names is None or w.seed in seed_names}
        for key, entry in entries.items():
            versions = entry.get('versions', {})
            # A seed name may be several seeds of one class joined with '+'.
            seed_ok = seed_names is None or any(part in seed_names for part in str(entry.get('seed')).split('+'))
            if CF.TRICK in versions:
                seed_ok = seed_ok and with_cardinality
                for step in entry['chain']:
                    if step['trick'] == CF.TRICK:
                        params = dict(step['params'])
                        params.pop('roles', None)
                        seed_ok = seed_ok and metadata.get(params.get('seed')) == params
            if all(PIGGYBACK_VERSIONS.get(trick) == version for trick, version in versions.items()) and seed_ok:
                cache.entries[key] = entry
            else:
                cache.dropped += 1
        # An entry whose certificate ends at another cached entry inherits that entry's versions, so it is dropped
        # with it; this guards against an upstream entry missing from the file altogether.
        changed = True
        while changed:
            changed = False
            for key in list(cache.entries):
                upstream = cache.entries[key].get('via_cache')
                if upstream is not None and upstream not in cache.entries:
                    del cache.entries[key]
                    cache.dropped += 1
                    changed = True
        return cache

    def valid_ids(self) -> Set[Tuple[int, ...]]:
        return {key_id(k) for k in self.entries}

    def known(self) -> Dict[str, Tuple[int, ...]]:
        """name -> id, for use as extra known gaps of a search."""
        return {f"cache:{k}": key_id(k) for k in self.entries}

    def record(self, report: GapReport, only_new: bool = True) -> int:
        """Stores every proven input of the report whose certificate has at least one transition (seeds and
        already-cached inputs are skipped). Returns the number of entries added."""
        added = 0
        seed_keys = set(report.seed_keys)
        index = report.explorer.index
        kind = 'structure' if index is None else 'class'
        assert self.keyed_by in (None, kind), f"this cache is keyed by {self.keyed_by}, the report by {kind}"
        self.keyed_by = kind
        for gid, chain in report.proven.items():
            key = id_key(gid)
            if not chain or gid in seed_keys or (only_new and key in self.entries):
                continue
            rep_structure = report.explorer.representatives.get(gid)
            members = index.members(gid) if index is not None else []
            seed = report.seed_hit.get(gid, '?')
            versions = {t.trick: PIGGYBACK_VERSIONS[t.trick] for t in chain}
            versions['metagraph'] = PIGGYBACK_VERSIONS['metagraph']   # with a class index the keys rest on the rules
            via_cache = None
            if seed.startswith('cache:'):
                # The certificate ends at a cached gap: this proof relies on that entry's proof too, so it inherits
                # its piggyback versions (transitively) and is invalidated with it.
                via_cache = seed[len('cache:'):]
                upstream = self.entries.get(via_cache, {})
                versions.update({t: v for t, v in upstream.get('versions', {}).items() if t not in versions})
                seed = upstream.get('seed', seed)
            self.entries[key] = {
                'id': list(map(int, gid)),
                'structure': structure_record(rep_structure) if rep_structure is not None else None,
                'class_members': [structure_record(m) for m in members
                                  if rep_structure is None or m.unique_unlabelled_id != rep_structure.unique_unlabelled_id],
                'seed': seed,
                'via_cache': via_cache,
                'chain': [{'trick': t.trick, 'params': _plain(t.params), 'source': list(map(int, t.source)),
                           'target': list(map(int, t.target)),
                           'via': None if t.via is None else list(map(int, t.via)),
                           'produced': None if t.produced is None else list(map(int, t.produced))} for t in chain],
                'versions': versions,
                'certificate': render_certificate(report.explorer, chain, report.seed_hit.get(gid, '?')),
            }
            added += 1
        return added

    def save(self) -> None:
        """Writes the cache through a temporary sibling file that replaces the destination atomically, so an
        interruption cannot leave a truncated file where a valid one stood; a bare filename saves in the
        current directory."""
        path = os.path.abspath(self.path)
        directory = os.path.dirname(path)
        os.makedirs(directory, exist_ok=True)
        fd, temporary = tempfile.mkstemp(dir=directory, prefix='.' + os.path.basename(path) + '.', suffix='.tmp')
        try:
            with os.fdopen(fd, 'w') as f:
                json.dump({'format': CACHE_FORMAT, 'keyed_by': self.keyed_by, 'piggyback_versions': PIGGYBACK_VERSIONS,
                           'entries': self.entries}, f, indent=1, sort_keys=True)
            os.chmod(temporary, _file_mode_for(path))
            os.replace(temporary, path)
        except BaseException:
            if os.path.exists(temporary):
                os.remove(temporary)
            raise

    def __len__(self) -> int:
        return len(self.entries)
