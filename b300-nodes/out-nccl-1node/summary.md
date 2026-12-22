# nccl-tests 1-node collective summary

- Generated: 2026-12-22 10:47:45
- Nodes: node5900-c1, node5901-c1 (each 8 x NVIDIA B300 SXM6 AC, single node, intra-node NVLink)
- Config: 1 thread, 1 MiB-16 GiB, 5 warmup + 20 iters
- Collectives: sendrecv, reduce, broadcast, gather, scatter, reduce_scatter, all_gather, all_reduce, alltoall, hypercube
- Reference: MIT aicr-benchmarks `results_b200.md`, Table 1 (b0027, 8x B200, NVLink 5.0 / NVSwitch), busbw at 900 GB/s NVLink max

Converged busbw = busbw at the largest message size, best of out-of-place / in-place (matches the reference methodology). busbw (bus bandwidth) is the figure of merit.

## Converged bus bandwidth by collective (GB/s)

| Collective | node5900-c1 | node5901-c1 | Reference (b0027) | node5900-c1 % of ref | node5901-c1 % of ref | Correctness |
|---|---:|---:|---:|---:|---:|---|
| sendrecv | 638.4 | 674.8 | 666 | 96% | 101% | PASS |
| reduce | 657.3 | 686.3 | 701 | 94% | 98% | PASS |
| broadcast | 670.5 | 682.7 | 691 | 97% | 99% | PASS |
| gather | 797.5 | 702.4 | 717 | 111% | 98% | PASS |
| scatter | 689.5 | 746.9 | 746 | 92% | 100% | PASS |
| reduce_scatter | 759.9 | 681.9 | 695 | 109% | 98% | PASS |
| all_gather | 646.0 | 684.7 | 684 | 94% | 100% | PASS |
| all_reduce | 914.3 | 823.1 | 841 | 109% | 98% | PASS |
| alltoall | 628.0 | 699.7 | 675 | 93% | 104% | PASS |
| hypercube | FAILED | FAILED | — | — | — | FAIL |

## Bus bandwidth vs message size (out-of-place busbw, GB/s)

### sendrecv

| Message size | node5900-c1 | node5901-c1 |
|-------------:|------:|------:|
| 1 MiB | 30.0 | 29.6 |
| 4 MiB | 65.4 | 62.3 |
| 16 MiB | 80.7 | 77.9 |
| 64 MiB | 87.2 | 85.3 |
| 256 MiB | 323.4 | 333.6 |
| 1 GiB | 619.4 | 637.1 |
| 4 GiB | 635.2 | 657.5 |
| 16 GiB | 638.4 | 674.8 |

### reduce

| Message size | node5900-c1 | node5901-c1 |
|-------------:|------:|------:|
| 1 MiB | 27.0 | 27.2 |
| 4 MiB | 100.8 | 101.0 |
| 16 MiB | 313.6 | 320.4 |
| 64 MiB | 504.8 | 509.8 |
| 256 MiB | 622.7 | 625.2 |
| 1 GiB | 663.1 | 689.3 |
| 4 GiB | 677.1 | 703.3 |
| 16 GiB | 654.1 | 685.4 |

### broadcast

| Message size | node5900-c1 | node5901-c1 |
|-------------:|------:|------:|
| 1 MiB | 29.6 | 27.4 |
| 4 MiB | 108.2 | 93.7 |
| 16 MiB | 330.0 | 300.4 |
| 64 MiB | 537.9 | 495.6 |
| 256 MiB | 664.4 | 610.7 |
| 1 GiB | 698.4 | 648.0 |
| 4 GiB | 713.1 | 665.9 |
| 16 GiB | 670.5 | 682.7 |

### gather

| Message size | node5900-c1 | node5901-c1 |
|-------------:|------:|------:|
| 1 MiB | 28.7 | 26.0 |
| 4 MiB | 109.9 | 103.2 |
| 16 MiB | 442.2 | 401.2 |
| 64 MiB | 681.7 | 600.5 |
| 256 MiB | 774.0 | 673.5 |
| 1 GiB | 778.6 | 685.5 |
| 4 GiB | 796.4 | 700.7 |
| 16 GiB | 797.5 | 702.4 |

### scatter

| Message size | node5900-c1 | node5901-c1 |
|-------------:|------:|------:|
| 1 MiB | 27.1 | 25.4 |
| 4 MiB | 107.0 | 100.5 |
| 16 MiB | 409.0 | 380.7 |
| 64 MiB | 609.2 | 603.1 |
| 256 MiB | 704.8 | 686.3 |
| 1 GiB | 683.0 | 728.5 |
| 4 GiB | 685.9 | 741.5 |
| 16 GiB | 689.5 | 746.9 |

### reduce_scatter

| Message size | node5900-c1 | node5901-c1 |
|-------------:|------:|------:|
| 1 MiB | 22.5 | 19.9 |
| 4 MiB | 89.9 | 81.2 |
| 16 MiB | 160.1 | 141.6 |
| 64 MiB | 456.4 | 409.1 |
| 256 MiB | 645.6 | 578.4 |
| 1 GiB | 706.3 | 631.2 |
| 4 GiB | 742.6 | 666.8 |
| 16 GiB | 758.9 | 681.5 |

### all_gather

| Message size | node5900-c1 | node5901-c1 |
|-------------:|------:|------:|
| 1 MiB | 18.6 | 18.2 |
| 4 MiB | 73.5 | 74.5 |
| 16 MiB | 132.0 | 139.0 |
| 64 MiB | 396.9 | 419.7 |
| 256 MiB | 554.8 | 583.7 |
| 1 GiB | 592.3 | 624.6 |
| 4 GiB | 626.5 | 663.5 |
| 16 GiB | 640.6 | 677.9 |

### all_reduce

| Message size | node5900-c1 | node5901-c1 |
|-------------:|------:|------:|
| 1 MiB | 38.7 | 40.2 |
| 4 MiB | 121.6 | 123.2 |
| 16 MiB | 256.7 | 262.8 |
| 64 MiB | 402.8 | 412.2 |
| 256 MiB | 717.0 | 641.9 |
| 1 GiB | 798.4 | 719.5 |
| 4 GiB | 904.4 | 810.4 |
| 16 GiB | 913.5 | 821.2 |

### alltoall

| Message size | node5900-c1 | node5901-c1 |
|-------------:|------:|------:|
| 1 MiB | 15.7 | 16.3 |
| 4 MiB | 58.7 | 52.9 |
| 16 MiB | 228.9 | 232.2 |
| 64 MiB | 404.0 | 417.8 |
| 256 MiB | 516.5 | 530.8 |
| 1 GiB | 586.7 | 605.1 |
| 4 GiB | 614.6 | 637.9 |
| 16 GiB | 628.0 | 653.3 |

### hypercube

_No data (run failed or produced no rows)._

