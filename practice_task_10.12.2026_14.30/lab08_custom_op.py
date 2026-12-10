r"""Lab 3.1 - Custom MPI reduction operator: distributed top-K merge (-np 6, K = 12).

Every rank draws 50,000 floats from ``default_rng(S + rank * 7919)`` and keeps its 12
largest unique values, sorted in descending order. A user-defined operator

    topk_merge(inbuf, inoutbuf, datatype):
        a = frombuffer(inbuf); b = frombuffer(inoutbuf)        # both sorted, length 12
        inoutbuf[:] = 12 largest of unique(concat(a, b)), descending

is registered with ``MPI.Op.Create(topk_merge, commute=True)`` and used in ``comm.Reduce``.
The merge is associative and commutative: the top-12 of a union does not depend on the
grouping or order (set union is associative/commutative, and "keep the 12 largest" commutes
with union). The script also checks this directly on the local top-12 lists.

Why a derived datatype: MPI may cut a reduction of ``count`` elements into pieces and call
the operator on each piece. Top-K is not element-wise, so the 12 values must never be split.
The reduction therefore uses ONE element of ``MPI.DOUBLE.Create_contiguous(12)``, which MPI
cannot split.

Verification: rank 0 gathers all 300,000 values, computes the global top 12 serially with
``np.unique`` and compares with ``np.array_equal``. Cleanup: ``op.Free()`` and
``block.Free()`` before MPI finalisation (the handles are checked to be NULL afterwards).

ANALYSIS
--------
The reduced top 12 equals the serial top 12 of all 300,000 values, value for value
(``np.array_equal`` True, 12/12 unique). The global maximum 0.999992772806867 came from
rank 2. The 12 winners come from five different ranks (1, 2, 3, 4, 5; rank 0's best value,
0.999929, is not good enough), so the merge really combined lists and did not just pick one. MS-MPI called the operator 5 times for 6 ranks (3 on rank 0, 1 on rank 2,
1 on rank 4: a binomial tree), i.e. size-1 pairwise merges, each on one whole 12-value block.
The ``assert a.size == K`` inside the operator never fired, which confirms that the
contiguous(12) datatype stopped MPI from splitting the block. Commutativity, associativity
and 8 different reduction orders all give the same answer. ``op.Free()`` and
``block.Free()`` were called on all ranks and both handles are NULL afterwards, so nothing
leaks into MPI_Finalize.

CAPTURED OUTPUT (pasted by run_labs.py)
---------------------------------------
<<<BEGIN CAPTURED OUTPUT>>>
$ "C:\Program Files\Microsoft MPI\Bin\mpiexec.EXE" -n 6 python lab08_custom_op.py
# 2026-12-10 15:02:32  (free RAM before run: 495 MiB)
==============================================================================
Lab 3.1 custom MPI.Op top-12 merge, 50,000 values per rank
user=aiblb  host=R1  S=998666032  (0x3b866f30)
MPI: Microsoft MPI 10.1.12498.16 | mpi4py 4.1.2 | Python 3.12.0 | ranks=6
rank PIDs: r0=46008, r1=40500, r2=33868, r3=34312, r4=32584, r5=11164
==============================================================================
local top-3 of each rank: r0: 0.999929080, 0.999927601, 0.999890800; r1: 0.999984614, 0.999955655, 0.999952214; r2: 0.999992773, 0.999969514, 0.999918285; r3: 0.999963944, 0.999959373, 0.999936174; r4: 0.999982201, 0.999958636, 0.999921860; r5: 0.999981105, 0.999967813, 0.999947514
operator invocations per rank during Reduce: [3, 0, 1, 0, 1, 0] (total 5 = size-1 merges)

#  | Reduce with custom op | serial top-12 of 300,000 | equal
---+-----------------------+--------------------------+------
1  | 0.999992772806867     | 0.999992772806867        | True 
2  | 0.999984614456478     | 0.999984614456478        | True 
3  | 0.999982201030022     | 0.999982201030022        | True 
4  | 0.999981104971846     | 0.999981104971846        | True 
5  | 0.999969514385360     | 0.999969514385360        | True 
6  | 0.999967812655513     | 0.999967812655513        | True 
7  | 0.999963943907989     | 0.999963943907989        | True 
8  | 0.999959372525353     | 0.999959372525353        | True 
9  | 0.999958636197981     | 0.999958636197981        | True 
10 | 0.999955654555716     | 0.999955654555716        | True 
11 | 0.999952213611191     | 0.999952213611191        | True 
12 | 0.999947514200442     | 0.999947514200442        | True 
np.array_equal(reduced, serial reference) = True; unique values in reduced result: 12/12
commutative merge(a,b)==merge(b,a): True; associative merge(merge(a,b),c)==merge(a,merge(b,c)): True; 8 permuted reduction orders all equal reference: True
op.Free() and datatype.Free() done on all ranks, handles now NULL: True
# exit code: 0
<<<END CAPTURED OUTPUT>>>
"""
import functools
import itertools

import numpy as np
from mpi4py import MPI

from mpilab_common import S, banner, log, table

K, NLOCAL = 12, 50_000
calls = {"n": 0}


def top_unique(values, k=K):
    u = np.unique(values)              # ascending, duplicates removed
    out = np.full(k, -np.inf)
    take = u[-k:][::-1]
    out[:len(take)] = take
    return out


def merge(a, b):
    return top_unique(np.concatenate([a, b]))


def topk_merge(inbuf, inoutbuf, datatype):
    a = np.frombuffer(inbuf, dtype=np.float64)
    b = np.frombuffer(inoutbuf, dtype=np.float64)
    assert a.size == K and b.size == K, "operator received a split block"
    b[:] = merge(a, b)                 # write the result in place into inoutbuf
    calls["n"] += 1


def main():
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    banner(comm, f"Lab 3.1 custom MPI.Op top-{K} merge, {NLOCAL:,} values per rank")
    data = np.random.default_rng(S + rank * 7919).random(NLOCAL)
    local = top_unique(data)

    block = MPI.DOUBLE.Create_contiguous(K)
    block.Commit()
    op = MPI.Op.Create(topk_merge, commute=True)
    result = np.empty(K) if rank == 0 else None
    comm.Reduce([local, 1, block], [result, 1, block] if rank == 0 else None, op=op, root=0)
    ncalls = comm.gather(calls["n"], root=0)

    everything = np.empty(NLOCAL * size) if rank == 0 else None
    comm.Gather(data, everything, root=0)
    locals_ = comm.gather(local, root=0)

    op.Free()
    block.Free()
    freed = (op == MPI.OP_NULL) and (block == MPI.DATATYPE_NULL)
    all_freed = comm.allreduce(freed, op=MPI.LAND)

    if rank == 0:
        ref = top_unique(everything)
        log("local top-3 of each rank: " + "; ".join(
            f"r{r}: " + ", ".join(f"{v:.9f}" for v in t[:3]) for r, t in enumerate(locals_)))
        log(f"operator invocations per rank during Reduce: {ncalls} (total {sum(ncalls)} = size-1 merges)")
        rows = [[i + 1, f"{result[i]:.15f}", f"{ref[i]:.15f}", result[i] == ref[i]] for i in range(K)]
        log("\n" + table(rows, ["#", "Reduce with custom op", "serial top-12 of 300,000", "equal"]))
        log(f"np.array_equal(reduced, serial reference) = {np.array_equal(result, ref)}; "
            f"unique values in reduced result: {len(np.unique(result))}/{K}")
        # associativity / commutativity checks on the real local lists
        orders = list(itertools.permutations(range(size)))[::97]
        same = all(np.array_equal(functools.reduce(merge, [locals_[i] for i in p]), ref) for p in orders)
        a, b, c = locals_[:3]
        log(f"commutative merge(a,b)==merge(b,a): {np.array_equal(merge(a, b), merge(b, a))}; "
            f"associative merge(merge(a,b),c)==merge(a,merge(b,c)): "
            f"{np.array_equal(merge(merge(a, b), c), merge(a, merge(b, c)))}; "
            f"{len(orders)} permuted reduction orders all equal reference: {same}")
        log(f"op.Free() and datatype.Free() done on all ranks, handles now NULL: {all_freed}")
        assert np.array_equal(result, ref) and all_freed


if __name__ == "__main__":
    main()
