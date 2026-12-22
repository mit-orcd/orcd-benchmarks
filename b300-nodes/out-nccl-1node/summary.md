# nccl-tests 1-node collective summary

- Generated: 2026-12-22 01:28:09
- Nodes: node5900-c1, node5901-c1 (each 8 x NVIDIA B300 SXM6 AC, single node, intra-node NVLink)
- Config: 1 thread, 1 MiB-16 GiB, 5 warmup + 20 iters
- Collectives: sendrecv, reduce, broadcast, gather, scatter, reduce_scatter, all_gather, all_reduce, alltoall, hypercube
- Reference: MIT aicr-benchmarks `results_b200.md`, Table 1 (b0027, 8x B200, NVLink 5.0 / NVSwitch), busbw at 900 GB/s NVLink max

Converged busbw = busbw at the largest message size, best of out-of-place / in-place (matches the reference methodology). busbw (bus bandwidth) is the figure of merit.

## Converged bus bandwidth by collective (GB/s)

| Collective | node5900-c1 | node5901-c1 | Reference (b0027) | node5900-c1 % of ref | node5901-c1 % of ref | Correctness |
|---|---:|---:|---:|---:|---:|---|
| sendrecv | 638.4 | 664.7 | 666 | 96% | 100% | PASS |
| reduce | 657.3 | 694.5 | 701 | 94% | 99% | PASS |
| broadcast | 670.5 | 675.2 | 691 | 97% | 98% | PASS |
| gather | 797.5 | 741.5 | 717 | 111% | 103% | PASS |
| scatter | 689.5 | 740.6 | 746 | 92% | 99% | PASS |
| reduce_scatter | 759.9 | 691.1 | 695 | 109% | 99% | PASS |
| all_gather | 646.0 | 700.5 | 684 | 94% | 102% | PASS |
| all_reduce | 914.3 | 869.3 | 841 | 109% | 103% | PASS |
| alltoall | 628.0 | 660.4 | 675 | 93% | 98% | PASS |
| hypercube | FAILED | FAILED | — | — | — | FAIL |

## Bus bandwidth vs message size (out-of-place busbw, GB/s)

### sendrecv

| Message size | node5900-c1 | node5901-c1 |
|-------------:|------:|------:|
| 1 MiB | 30.0 | 32.1 |
| 4 MiB | 65.4 | 66.4 |
| 16 MiB | 80.7 | 83.4 |
| 64 MiB | 87.2 | 89.9 |
| 256 MiB | 323.4 | 351.3 |
| 1 GiB | 619.4 | 645.8 |
| 4 GiB | 635.2 | 660.1 |
| 16 GiB | 638.4 | 664.7 |

### reduce

| Message size | node5900-c1 | node5901-c1 |
|-------------:|------:|------:|
| 1 MiB | 27.0 | 25.6 |
| 4 MiB | 100.8 | 95.3 |
| 16 MiB | 313.6 | 313.6 |
| 64 MiB | 504.8 | 501.1 |
| 256 MiB | 622.7 | 613.0 |
| 1 GiB | 663.1 | 671.8 |
| 4 GiB | 677.1 | 690.5 |
| 16 GiB | 654.1 | 694.5 |

### broadcast

| Message size | node5900-c1 | node5901-c1 |
|-------------:|------:|------:|
| 1 MiB | 29.6 | 27.2 |
| 4 MiB | 108.2 | 96.5 |
| 16 MiB | 330.0 | 302.7 |
| 64 MiB | 537.9 | 486.9 |
| 256 MiB | 664.4 | 603.8 |
| 1 GiB | 698.4 | 641.5 |
| 4 GiB | 713.1 | 657.5 |
| 16 GiB | 670.5 | 675.2 |

### gather

| Message size | node5900-c1 | node5901-c1 |
|-------------:|------:|------:|
| 1 MiB | 28.7 | 26.9 |
| 4 MiB | 109.9 | 110.5 |
| 16 MiB | 442.2 | 426.0 |
| 64 MiB | 681.7 | 637.2 |
| 256 MiB | 774.0 | 714.4 |
| 1 GiB | 778.6 | 724.0 |
| 4 GiB | 796.4 | 739.7 |
| 16 GiB | 797.5 | 741.5 |

### scatter

| Message size | node5900-c1 | node5901-c1 |
|-------------:|------:|------:|
| 1 MiB | 27.1 | 26.1 |
| 4 MiB | 107.0 | 103.4 |
| 16 MiB | 409.0 | 393.0 |
| 64 MiB | 609.2 | 600.1 |
| 256 MiB | 704.8 | 682.4 |
| 1 GiB | 683.0 | 722.3 |
| 4 GiB | 685.9 | 735.1 |
| 16 GiB | 689.5 | 740.6 |

### reduce_scatter

| Message size | node5900-c1 | node5901-c1 |
|-------------:|------:|------:|
| 1 MiB | 22.5 | 20.5 |
| 4 MiB | 89.9 | 84.3 |
| 16 MiB | 160.1 | 143.1 |
| 64 MiB | 456.4 | 413.3 |
| 256 MiB | 645.6 | 585.0 |
| 1 GiB | 706.3 | 638.6 |
| 4 GiB | 742.6 | 675.5 |
| 16 GiB | 758.9 | 689.2 |

### all_gather

| Message size | node5900-c1 | node5901-c1 |
|-------------:|------:|------:|
| 1 MiB | 18.6 | 18.3 |
| 4 MiB | 73.5 | 77.2 |
| 16 MiB | 132.0 | 136.3 |
| 64 MiB | 396.9 | 411.0 |
| 256 MiB | 554.8 | 580.3 |
| 1 GiB | 592.3 | 618.0 |
| 4 GiB | 626.5 | 656.3 |
| 16 GiB | 640.6 | 695.1 |

### all_reduce

| Message size | node5900-c1 | node5901-c1 |
|-------------:|------:|------:|
| 1 MiB | 38.7 | 40.2 |
| 4 MiB | 121.6 | 124.6 |
| 16 MiB | 256.7 | 264.6 |
| 64 MiB | 402.8 | 416.5 |
| 256 MiB | 717.0 | 649.6 |
| 1 GiB | 798.4 | 727.1 |
| 4 GiB | 904.4 | 820.7 |
| 16 GiB | 913.5 | 831.6 |

### alltoall

| Message size | node5900-c1 | node5901-c1 |
|-------------:|------:|------:|
| 1 MiB | 15.7 | 16.1 |
| 4 MiB | 58.7 | 59.9 |
| 16 MiB | 228.9 | 246.3 |
| 64 MiB | 404.0 | 424.0 |
| 256 MiB | 516.5 | 538.5 |
| 1 GiB | 586.7 | 611.6 |
| 4 GiB | 614.6 | 645.7 |
| 16 GiB | 628.0 | 660.4 |

### hypercube

_No data (run failed or produced no rows)._

