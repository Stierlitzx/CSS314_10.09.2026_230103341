r"""Lab 4.2 - Communicator splitting and hierarchical aggregation (-np 8).

  * ``sub_comm = comm.Split(color=rank % 2, key=rank)``  -> even group {0,2,4,6}, odd {1,3,5,7}
  * ``shm_comm = comm.Split_type(MPI.COMM_TYPE_SHARED)`` -> ranks that can share memory
    (one node here, so all 8)
  * each rank: ``v = default_rng(S + rank).random(500)``
  * ``sub_comm.Exscan(v, prefix, MPI.SUM)``: rank k of a group gets the element-wise sum of the
    vectors of group ranks 0..k-1. MPI leaves the result on sub-rank 0 undefined, so it is set
    to zeros explicitly.
  * group total: ``sub_comm.Reduce(v, total, root=0)``
  * inter-communicator: ``sub_comm.Create_intercomm(0, comm, remote_leader, tag)`` is called by
    *every* member of both groups (it is collective). Local leader = sub-rank 0, remote leader
    = world rank of the other group's sub-rank 0 (world 1 for the even group, world 0 for the
    odd one). Only the two leaders exchange their totals (``Sendrecv`` on the
    inter-communicator, where dest/source are ranks in the *remote* group). Each leader then
    broadcasts the other group's total inside its own group.
  * inter-group checksum = sum(own total) + sum(remote total). It must equal the global sum of
    all 8 vectors, which is checked against ``comm.allreduce``.
Exscan is checked on every rank by rebuilding the lower ranks' vectors from their seeds.

ANALYSIS
--------
Mapping: even world ranks 0,2,4,6 became sub-ranks 0..3 of color 0, odd ranks 1,3,5,7 became
sub-ranks 0..3 of color 1 (key = world rank keeps the order). ``Split_type(SHARED)`` produced
one 8-rank communicator with shm_rank = world_rank, because every rank runs on host R1. On a
multi-node cluster it would give one communicator per node. Each side of the inter-communicator
sees a remote group of 4.

Exscan: the prefix on sub-rank k matches the sum of the lower group members' vectors with
error 0.0 on every rank. Sub-rank 0 was set to zero by hand, because MPI leaves it undefined.
The sums of the prefixes grow by about 250 per step (500 uniforms with mean 0.5 per vector).

Hierarchical result: color 0 total = 994.464003, color 1 total = 1005.178407. Only world
ranks 0 and 1 (the leaders) exchanged them over the inter-communicator, and each group got
the other's total by a Bcast. All 8 ranks print the same inter-group checksum
1999.642410, which equals the flat ``comm.allreduce`` of all 8 vectors. This is the two-level
pattern: reduce inside the group, exchange between leaders only, broadcast back. Only one
message crossed between the groups instead of all-to-all traffic.

CAPTURED OUTPUT (pasted by run_labs.py)
---------------------------------------
<<<BEGIN CAPTURED OUTPUT>>>
$ "C:\Program Files\Microsoft MPI\Bin\mpiexec.EXE" -n 8 python lab12_comm_split.py
# 2026-12-10 15:04:58  (free RAM before run: 489 MiB)
==============================================================================
Lab 4.2 Split / Split_type / Exscan / Create_intercomm
user=aiblb  host=R1  S=998666032  (0x3b866f30)
MPI: Microsoft MPI 10.1.12498.16 | mpi4py 4.1.2 | Python 3.12.0 | ranks=8
rank PIDs: r0=38048, r1=20548, r2=44588, r3=16656, r4=23656, r5=41948, r6=39072, r7=8556
==============================================================================
world_rank | color | sub_rank | shm_rank | shm_size | remote size | sum(Exscan prefix) | Exscan err | own group total | remote group total | inter-group checksum | == world sum
-----------+-------+----------+----------+----------+-------------+--------------------+------------+-----------------+--------------------+----------------------+-------------
0          | 0     | 0        | 0        | 8        | 4           | 0.000000           | 0.0e+00    | 994.464003      | 1005.178407        | 1999.642410          | True        
1          | 1     | 0        | 1        | 8        | 4           | 0.000000           | 0.0e+00    | 1005.178407     | 994.464003         | 1999.642410          | True        
2          | 0     | 1        | 2        | 8        | 4           | 253.207247         | 0.0e+00    | 994.464003      | 1005.178407        | 1999.642410          | True        
3          | 1     | 1        | 3        | 8        | 4           | 248.851616         | 0.0e+00    | 1005.178407     | 994.464003         | 1999.642410          | True        
4          | 0     | 2        | 4        | 8        | 4           | 490.852109         | 0.0e+00    | 994.464003      | 1005.178407        | 1999.642410          | True        
5          | 1     | 2        | 5        | 8        | 4           | 497.785727         | 0.0e+00    | 1005.178407     | 994.464003         | 1999.642410          | True        
6          | 0     | 3        | 6        | 8        | 4           | 747.729317         | 0.0e+00    | 994.464003      | 1005.178407        | 1999.642410          | True        
7          | 1     | 3        | 7        | 8        | 4           | 754.465821         | 0.0e+00    | 1005.178407     | 994.464003         | 1999.642410          | True        
world sum of all 8 vectors (comm.allreduce) = 1999.642410
all checksums agree: True; all Exscan errors <= 1e-12: True
processor name(s): R1 - COMM_TYPE_SHARED put all 8 ranks in one shared-memory communicator
# exit code: 0
<<<END CAPTURED OUTPUT>>>
"""
import math

import numpy as np
from mpi4py import MPI

from mpilab_common import S, banner, log, table

NV = 500


def main():
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    banner(comm, "Lab 4.2 Split / Split_type / Exscan / Create_intercomm")
    color = rank % 2
    sub = comm.Split(color, key=rank)
    shm = comm.Split_type(MPI.COMM_TYPE_SHARED)
    srank = sub.Get_rank()

    v = np.random.default_rng(S + rank).random(NV)

    prefix = np.zeros(NV)
    sub.Exscan(v, prefix, op=MPI.SUM)
    if srank == 0:
        prefix[:] = 0.0                    # undefined by the standard on rank 0
    lower = [r for r in range(color, rank, 2)]  # world ranks of this group below me
    ref = np.zeros(NV)
    for r in lower:
        ref = ref + np.random.default_rng(S + r).random(NV)
    exscan_err = float(np.max(np.abs(prefix - ref)))

    total = np.empty(NV) if srank == 0 else None
    sub.Reduce(v, total, op=MPI.SUM, root=0)

    remote_leader = 1 - color              # world rank of the other group's leader
    inter = sub.Create_intercomm(0, comm, remote_leader, tag=77)
    remote_total = np.empty(NV)
    if srank == 0:
        inter.Sendrecv(total, dest=0, sendtag=5, recvbuf=remote_total, source=0, recvtag=5)
    sub.Bcast(remote_total, root=0)
    own_total = total if srank == 0 else np.empty(NV)
    sub.Bcast(own_total, root=0)
    checksum = math.fsum(own_total) + math.fsum(remote_total)
    world_sum = comm.allreduce(math.fsum(v), op=MPI.SUM)

    row = [rank, color, srank, shm.Get_rank(), shm.Get_size(), inter.Get_remote_size(),
           f"{math.fsum(prefix):.6f}", f"{exscan_err:.1e}", f"{math.fsum(own_total):.6f}",
           f"{math.fsum(remote_total):.6f}", f"{checksum:.6f}",
           math.isclose(checksum, world_sum, rel_tol=1e-12)]
    rows = comm.gather(row, root=0)
    if rank == 0:
        log(table(rows, ["world_rank", "color", "sub_rank", "shm_rank", "shm_size", "remote size",
                         "sum(Exscan prefix)", "Exscan err", "own group total", "remote group total",
                         "inter-group checksum", "== world sum"]))
        log(f"world sum of all 8 vectors (comm.allreduce) = {world_sum:.6f}")
        log(f"all checksums agree: {all(r[-1] for r in rows)}; all Exscan errors <= 1e-12: "
            f"{all(float(r[7]) <= 1e-12 for r in rows)}")
        log(f"processor name(s): {MPI.Get_processor_name()} - COMM_TYPE_SHARED put all {shm.Get_size()} "
            f"ranks in one shared-memory communicator")
    inter.Free()
    sub.Free()
    shm.Free()


if __name__ == "__main__":
    main()
