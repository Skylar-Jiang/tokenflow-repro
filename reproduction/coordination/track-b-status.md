# Track B coordination

Base of development branch `17a3ec7d674d9016f5a65f7a64ee1ca00ca0107f`. Engine patch base `2f2ec646a0ab495df9262d961c5ad30743bf49b4`. The RTX 5060 release under `integration/rtx5060-full-20261203/` remains the reference for the 223 prior runs. The RTX 4090 data remains on its existing paths.

| Module | Delivery | Local validation | Next native Linux validation |
| --- | --- | --- | --- |
| Table 2 | `01-host-pool.patch`, `02-table2.patch`, optional `03-table2-observability.patch`, documented launcher and checker | Patch stack applies to clean official source. Four-variant Qwen smoke in progress. | Run the smoke first, then verify physical overlap with CUPTI and run the matched 8B matrix. |
| Andes | Audit pending after Table 2 handoff | Existing port produced 2,208 decisions and zero victim proposals. | Await patched scheduler and directed test. |
| BurstGPT | Pending | Earlier 20-minute replay and fingerprint are reference results. | Calibrate separately for 8B. |
| Innovation | Pending | Earlier hysteresis diagnostic and aging trade-off are reference results. | Await isolated mechanism patch. |

The portable Table 2 stack uses the official tick-based schedule and native HiCache backend. WSL mapped writes and batching are prior platform-specific experiments in the RTX 5060 release.
