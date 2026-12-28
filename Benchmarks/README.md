# Benchmark Results

This directory contains the benchmark results organized by the Amazon EC2 instance used to run the experiments.

| Directory | EC2 instance | Physical cores | Logical CPUs | RAM |
|---|---|---:|---:|---:|
| `r7i_2xlarge/` | r7i.2xlarge | 4 | 8 | 64 GiB |
| `c7i_8xlarge/` | c7i.8xlarge | 16 | 32 | 64 GiB |

Both instances use fourth-generation Intel Xeon Scalable processors (Sapphire Rapids) and a 200 GiB EBS gp3 SSD provisioned with 8000 IOPS and a throughput of 500 MiB/s.

The results are stored separately to facilitate the comparison of computational performance under different levels of CPU parallelism while maintaining the same nominal memory capacity and provisioned storage configuration.