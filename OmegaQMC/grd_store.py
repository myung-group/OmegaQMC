"""Layouts of the force data in ``<prefix>.grd.h5``.

Two layouts are written, recorded in the file attributes
``grd_storage`` and ``grd_format_version`` (a file without them is
``'samples'``, format 1):

``'samples'`` (format 1)
    Every sample's force terms: ``grd_ee_en/<blk>``, ``grd_ke/<blk>``
    and ``grd_logpsi/<blk>`` of shape ``(num_steps * num_walkers,
    natom, 3)`` (step-major), ``local_energies/<blk>`` of shape
    ``(num_steps, num_walkers)``, and for each secondary PGCS state
    ``<label>`` the same under ``grd_*/<label>/<blk>``,
    ``local_energies/<label>/<blk>`` and the weights
    ``fragment_weights/<label>/<blk>``.

``'grouped'`` (format 2)
    Per block, walker group and state, float64 sums over the group's
    samples, in the HDF5 group ``grouped``.  The walkers of a block
    are split into ``num_groups`` contiguous groups (sizes differ by
    at most one walker; a group is empty when there are fewer walkers
    than groups); a group's samples are all steps of its walkers.
    Datasets, with the block axis first (rows in the order written;
    ``block_index`` gives each row's block number):

    * ``block_index``, ``num_steps``, ``num_walkers``: (B,) int64.
    * ``shift``: (B,) float64, the block's mean reference local
      energy ``c``; energies enter the sums as ``E_L - c`` so that the
      Pulay difference ``<w E_L g> - E_V <w g>`` loses no precision to
      the size of ``E_L``.
    * ``n``: (B, G) int64, samples per group.
    * ``sum_w``, ``sum_w2``, ``max_w``, ``sum_we`` (``sum w (E_L -
      c)``), ``sum_we2`` (``sum w (E_L - c)^2``), ``max_abs_de``
      (``max |E_L(T R) - E_L(R)|``): (B, S, G) float64.
    * ``sum_w_grd_ee_en``, ``sum_w_grd_ke``, ``sum_w_grd_logpsi``,
      ``sum_w_e_grd_logpsi`` (``sum w (E_L - c) grd_logpsi``):
      (B, S, G, natom, 3) float64.

    The state axis follows the attribute ``state_labels`` (``''`` is
    the reference, whose weights are 1).  For a secondary state ``w``
    is the PGCS weight ``psi^2(T R) / psi^2(R)`` and ``E_L``, ``grd_*``
    are taken at ``T R``, as in the samples layout.

Per block the grouped layout takes ``8 (4 + G (1 + S (6 + 12
natom)))`` bytes (S states including the reference, G groups), against
``8 S N (1 + 9 natom) + 8 (S - 1) N`` for the samples layout with
``N = num_steps * num_walkers`` samples.  The parameter-response data
of the ``'zvzb2'`` estimator have no grouped form; that estimator
writes the samples layout.
"""

import warnings

import h5py
import numpy as np

GRD_STORAGES = ('grouped', 'samples')
GRD_FORMAT_VERSION = {'samples': 1, 'grouped': 2}
DEFAULT_GRD_NUM_GROUPS = 100
GROUPED = 'grouped'
REF_LABEL = ''

GROUP_SCALARS = ('sum_w', 'sum_w2', 'max_w', 'sum_we', 'sum_we2',
                 'max_abs_de')
GROUP_VECTORS = ('sum_w_grd_ee_en', 'sum_w_grd_ke', 'sum_w_grd_logpsi',
                 'sum_w_e_grd_logpsi')


def check_grd_storage(storage, num_groups):
    """Validate the *grd_storage* and *grd_num_groups* arguments."""
    if storage not in GRD_STORAGES:
        raise ValueError(f"grd_storage must be one of {GRD_STORAGES},"
                         f" got {storage!r}")
    if (isinstance(num_groups, bool) or not isinstance(
            num_groups, (int, np.integer)) or num_groups < 1):
        raise ValueError("grd_num_groups must be a positive int,"
                         f" got {num_groups!r}")


def grd_storage_of(f):
    """Layout of an open gradient file: ``'grouped'`` or ``'samples'``."""
    return str(f.attrs.get('grd_storage', 'samples'))


def set_grd_storage_attrs(f, storage, num_groups):
    """Record the layout in the attributes of a new gradient file."""
    f.attrs['grd_storage'] = storage
    f.attrs['grd_format_version'] = GRD_FORMAT_VERSION[storage]
    if storage == 'grouped':
        f.attrs['grd_num_groups'] = int(num_groups)


def resolve_restart_storage(path, storage, num_groups):
    """Layout and group count to append to an existing file with.

    A restart continues in the layout of the file it extends (a file
    without the attribute is ``'samples'``), warning when that differs
    from the requested one.  Returns ``(storage, num_groups)``.
    """
    try:
        with h5py.File(path, 'r') as f:
            have = grd_storage_of(f)
            have_g = int(f.attrs.get('grd_num_groups', num_groups))
    except (OSError, KeyError):
        return storage, num_groups
    if have != storage or (have == 'grouped' and have_g != num_groups):
        warnings.warn(
            f"{path} is in the {have!r} layout"
            + (f" with {have_g} walker groups" if have == 'grouped'
               else "")
            + f"; the restart continues in it (requested {storage!r}"
            + (f" with {num_groups} groups" if storage == 'grouped'
               else "") + ")",
            stacklevel=3)
    return have, have_g


def set_inradius_attrs(f, inradius_scale, frag_ids, frag_inradii):
    """Record the in-spheres of the fragment-local PGCS map.

    Writes the attributes ``inradius_scale`` (float),
    ``frag_ids`` (int64) and ``frag_inradii`` (float64, bohr; ``inf``
    for a single-fragment molecule) to the HDF5 object *f*; see
    :func:`OmegaQMC.symm.fragments.scale_frag_inradii`.
    """
    f.attrs['inradius_scale'] = float(inradius_scale)
    f.attrs['frag_ids'] = np.asarray(frag_ids, dtype=np.int64)
    f.attrs['frag_inradii'] = np.asarray(frag_inradii, dtype=np.float64)


def resolve_restart_inradius_scale(path, inradius_scale):
    """In-radius scale to append to an existing gradient file with.

    The images of a restart must use the in-spheres of the file they
    extend, or its blocks would mix two estimators: the restart keeps
    the file's ``inradius_scale`` (1.0 for a file written before the
    attribute existed), warning when it differs from the requested
    one.  A file that cannot be read returns *inradius_scale*.
    """
    try:
        with h5py.File(path, 'r') as f:
            have = float(f.attrs.get('inradius_scale', 1.0))
    except (OSError, KeyError, TypeError, ValueError):
        return float(inradius_scale)
    if have != float(inradius_scale):
        warnings.warn(
            f"{path} was written with inradius_scale={have:g}; the "
            f"restart continues with it (requested "
            f"{float(inradius_scale):g})", stacklevel=3)
    return have


def walker_group_sizes(num_walkers, num_groups):
    """Walkers per group: contiguous, sizes differ by at most one."""
    q, r = divmod(int(num_walkers), int(num_groups))
    return np.array([q + 1] * r + [q] * (num_groups - r), dtype=np.int64)


def _group_matrix(num_walkers, num_groups):
    """(G, W) 0/1 matrix summing walkers into their groups."""
    sizes = walker_group_sizes(num_walkers, num_groups)
    gid = np.repeat(np.arange(num_groups), sizes)
    m = np.zeros((num_groups, num_walkers))
    m[gid, np.arange(num_walkers)] = 1.0
    return m, gid


def reduce_state(ee_en, ke, logpsi, e_loc, w, e_ref, shift,
                 num_steps, num_walkers, num_groups):
    """Group sums of one state over one block, in float64.

    Parameters
    ----------
    ee_en, ke, logpsi : array, (num_steps * num_walkers, natom, 3)
        Per-sample force terms, step-major.
    e_loc : array, (num_steps * num_walkers,) or (num_steps,
        num_walkers)
        Local energies at the configurations the terms are taken at.
    w : array or None
        PGCS weights of the samples; ``None`` for the reference (1).
    e_ref : array or None
        Reference local energies E_L(R) of the same samples, for
        ``max_abs_de``; ``None`` for the reference state (0).
    shift : float
        The block's energy shift ``c``.

    Returns
    -------
    dict
        ``'n'`` (G,) and every key of :data:`GROUP_SCALARS` (G,) and
        :data:`GROUP_VECTORS` (G, natom, 3).
    """
    S, W, G = int(num_steps), int(num_walkers), int(num_groups)
    f64 = np.float64

    def sw_(a, tail=()):
        return np.asarray(a, dtype=f64).reshape((S, W) + tail)

    natom = int(np.shape(ee_en)[-2])
    vt = (natom, 3)
    e = sw_(e_loc) - float(shift)
    wt = np.ones((S, W)) if w is None else sw_(w)
    gmat, gid = _group_matrix(W, G)

    def gsum(x):                       # (S, W, ...) -> (G, ...)
        xw = x.sum(axis=0)
        return (gmat @ xw.reshape(W, -1)).reshape((G,) + xw.shape[1:])

    def gmax(x):                       # (S, W) -> (G,), 0 if empty
        out = np.zeros(G)
        np.maximum.at(out, gid, x.max(axis=0))
        return out

    we = wt * e
    lp = sw_(logpsi, vt)
    out = {
        'n': np.asarray(walker_group_sizes(W, G) * S, dtype=np.int64),
        'sum_w': gsum(wt), 'sum_w2': gsum(wt * wt), 'max_w': gmax(wt),
        'sum_we': gsum(we), 'sum_we2': gsum(we * e),
        'max_abs_de': (np.zeros(G) if e_ref is None
                       else gmax(np.abs(sw_(e_loc) - sw_(e_ref)))),
        'sum_w_grd_ee_en': gsum(wt[..., None, None] * sw_(ee_en, vt)),
        'sum_w_grd_ke': gsum(wt[..., None, None] * sw_(ke, vt)),
        'sum_w_grd_logpsi': gsum(wt[..., None, None] * lp),
        'sum_w_e_grd_logpsi': gsum(we[..., None, None] * lp),
    }
    return out


def write_grouped_block(f, block_cnt, labels, state_sums, shift,
                        num_steps, num_walkers, num_groups):
    """Write (or, on a restart, overwrite) one block's group sums.

    *labels* are the secondary state labels in their order; the state
    axis is ``[''] + labels``.  *state_sums* maps ``None`` and each
    label to the dict of :func:`reduce_state`.
    """
    all_labels = [REF_LABEL] + list(labels)
    S, G = len(all_labels), int(num_groups)
    natom = state_sums[None]['sum_w_grd_ee_en'].shape[-2]
    if grd_storage_of(f) != 'grouped':
        if 'grd_storage' in f.attrs or 'local_energies' in f:
            raise ValueError(f"{f.filename} is in the samples layout;"
                             " cannot append grouped blocks")
        set_grd_storage_attrs(f, 'grouped', G)
    if GROUPED not in f:
        g = f.create_group(GROUPED)
        g.attrs['state_labels'] = np.array(
            all_labels, dtype=h5py.string_dtype())
        g.attrs['num_groups'] = G

        def mk(name, tail, dtype):
            g.create_dataset(name, shape=(0,) + tail,
                             maxshape=(None,) + tail, dtype=dtype,
                             chunks=(1,) + tail if tail else (256,))
        for name in ('block_index', 'num_steps', 'num_walkers'):
            mk(name, (), np.int64)
        mk('shift', (), np.float64)
        mk('n', (G,), np.int64)
        for name in GROUP_SCALARS:
            mk(name, (S, G), np.float64)
        for name in GROUP_VECTORS:
            mk(name, (S, G, natom, 3), np.float64)
    g = f[GROUPED]
    have = _labels(g)
    if have != all_labels:
        raise ValueError(f"{f.filename}: grouped states {have} differ"
                         f" from this run's {all_labels}")
    bi = g['block_index']
    rows = np.flatnonzero(bi[()] == int(block_cnt))
    if rows.size:
        r = int(rows[0])
    else:
        r = bi.shape[0]
        for name in g:
            g[name].resize(r + 1, axis=0)
    bi[r] = int(block_cnt)
    g['num_steps'][r] = int(num_steps)
    g['num_walkers'][r] = int(num_walkers)
    g['shift'][r] = float(shift)
    g['n'][r] = state_sums[None]['n']
    for name in GROUP_SCALARS + GROUP_VECTORS:
        g[name][r] = np.stack(
            [state_sums[None if lab == REF_LABEL else lab][name]
             for lab in all_labels])


def write_block(f, block_cnt, num_groups, local_energies, ref_terms,
                combo_terms):
    """Reduce one block's per-sample data and write it, grouped.

    Parameters
    ----------
    f : h5py.File
    block_cnt : int
    num_groups : int
    local_energies : array, (num_steps, num_walkers)
        Reference E_L(R).
    ref_terms : tuple
        ``(ee_en, ke, logpsi)`` of the reference samples.
    combo_terms : dict
        ``label -> (ee_en, ke, logpsi, w, e_loc)`` of each secondary
        state, in the order of the state axis.
    """
    el = np.asarray(local_energies, dtype=np.float64)
    S, W = el.shape
    shift = float(el.mean())
    sums = {None: reduce_state(*ref_terms, el, None, None, shift,
                               S, W, num_groups)}
    for label, (ee_en, ke, lp, w, e_t) in combo_terms.items():
        sums[label] = reduce_state(ee_en, ke, lp, e_t, w, el, shift,
                                   S, W, num_groups)
    write_grouped_block(f, block_cnt, list(combo_terms), sums, shift,
                        S, W, num_groups)


# ------------------------------------------------------------- readers

def _labels(g):
    return [x.decode() if isinstance(x, bytes) else str(x)
            for x in g.attrs['state_labels']]


class GroupedReader:
    """Row access to the ``grouped`` layout of an open file."""

    def __init__(self, f):
        g = f[GROUPED]
        self.g = g
        labels = _labels(g)
        self.index = {None if lab == REF_LABEL else lab: i
                      for i, lab in enumerate(labels)}
        self.combo_labels = sorted(lab for lab in labels
                                   if lab != REF_LABEL)
        bi = np.asarray(g['block_index'][()], dtype=np.int64)
        # the last row written for a block wins (restart overwrites)
        self.row_of = {int(b): i for i, b in enumerate(bi)}
        self.block_nums = sorted(self.row_of)
        self.shift = np.asarray(g['shift'][()], dtype=np.float64)
        self._row = (None, None)

    def _scalar_row(self, r):
        # one row (all states) cached: callers loop over states
        if self._row[0] != r:
            row = {name: np.asarray(self.g[name][r], dtype=np.float64)
                   for name in GROUP_SCALARS}
            row['n'] = np.asarray(self.g['n'][r], dtype=np.int64)
            self._row = (r, row)
        return self._row[1]

    def scalars(self, block, label):
        """Dict of the (G,) scalar sums, ``'n'`` and ``'shift'``."""
        r, k = self.row_of[int(block)], self.index[label]
        row = self._scalar_row(r)
        out = {name: row[name][k] for name in GROUP_SCALARS}
        out['n'] = row['n']
        out['shift'] = float(self.shift[r])
        return out

    def vectors(self, block):
        """Dict of the (S, G, natom, 3) vector sums of one block."""
        r = self.row_of[int(block)]
        return {name: np.asarray(self.g[name][r], dtype=np.float64)
                for name in GROUP_VECTORS}

    def ref_energy_sum(self, block):
        """``(sum E_L(R), N)`` over the block's samples."""
        s = self.scalars(block, None)
        n = int(s['n'].sum())
        return s['shift'] * n + float(s['sum_we'].sum()), n

    def state_energy(self, block, label):
        """``sum w E_L / sum w`` of a state over the block."""
        s = self.scalars(block, label)
        return s['shift'] + float(s['sum_we'].sum() / s['sum_w'].sum())


def file_block_nums(f):
    """Sorted block numbers of a gradient file in either layout."""
    if grd_storage_of(f) == 'grouped':
        return GroupedReader(f).block_nums
    return sorted(int(k) for k in f['local_energies'] if k.isdigit())


def file_combo_labels(f):
    """Sorted secondary state labels of a file in either layout."""
    if grd_storage_of(f) == 'grouped':
        return GroupedReader(f).combo_labels
    if 'fragment_weights' not in f:
        return []
    return sorted(k for k in f['fragment_weights']
                  if isinstance(f['fragment_weights'][k], h5py.Group))


# ----------------------------------------------------------- converter

def group_grd_file(src, dst, num_groups=DEFAULT_GRD_NUM_GROUPS):
    """Write a grouped copy of a samples-layout gradient file.

    Copies ``grd_nn``, ``system`` and the file attributes, and reduces
    every block with :func:`reduce_state`, exactly as the driver
    writes a grouped file.  A secondary state without
    ``local_energies/<label>`` takes the reference E_L(R), as the
    readers of the samples layout do.  Files with the parameter
    response of the ``'zvzb2'`` estimator are refused, since that has
    no grouped form.
    """
    check_grd_storage('grouped', num_groups)
    with h5py.File(src, 'r') as fi, h5py.File(dst, 'w') as fo:
        if grd_storage_of(fi) != 'samples':
            raise ValueError(f"{src} is not in the samples layout")
        if 'O_params' in fi:
            raise ValueError(f"{src} holds zvzb2 parameter-response"
                             " data, which has no grouped form")
        for k, v in fi.attrs.items():
            fo.attrs[k] = v
        set_grd_storage_attrs(fo, 'grouped', num_groups)
        for k in fi:
            if k in ('grd_nn', 'system', 'timestamps'):
                fi.copy(fi[k], fo, name=k)
        labels = file_combo_labels(fi)
        for b in file_block_nums(fi):
            bcs = f'{b}'
            el = fi['local_energies'][bcs][()]
            ref = tuple(fi[k][bcs][()] for k in
                        ('grd_ee_en', 'grd_ke', 'grd_logpsi'))
            combos = {}
            for lab in labels:
                le = fi['local_energies']
                e_t = (le[lab][bcs][()]
                       if lab in le and bcs in le[lab] else el)
                combos[lab] = tuple(
                    fi[k][lab][bcs][()] for k in
                    ('grd_ee_en', 'grd_ke', 'grd_logpsi')) + (
                    fi['fragment_weights'][lab][bcs][()], e_t)
            write_block(fo, b, num_groups, el, ref, combos)
