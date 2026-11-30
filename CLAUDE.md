# CLAUDE.md

Read and follow [`AGENTS.md`](AGENTS.md) as the single source of truth for this repository before executing any command.

## Critical Reminders for Claude Code

1. **No Docker**: AutoDL containers have no Docker daemon; never run `docker build` / `docker run` / `docker compose`.
2. **Three-Disk Rule**:
   - `/` (30 GB): keep `< 80%`, no models/venvs/caches.
   - `/root/autodl-fs` (600 GB AutoFS): models, repos, scripts only; **no venvs**.
   - `/root/autodl-tmp` (50 GB SSD): venvs, caches, compiled `.so`, logs; clean pip/uv cache to keep `>= 10 GB` free.
3. **Model Download**: Do NOT use `hf_xet` (triggers `401 Unauthorized` without `HF_TOKEN` over `network_turbo`) or public-WAN direct mirrors (capped at 11 MiB/s on AutoDL CPU nodes). Always use [`autodl-scripts/00_download_model.sh`](autodl-scripts/00_download_model.sh) (`HF LFS + network_turbo + aria2c -j 1 -x 8 -s 8`).
4. **Stage 2 SM120 & 440 GB RAM**:
   - Target: 4 × RTX PRO 6000 Blackwell (`sm_120`, PCIe Gen 5), 440 GB RAM.
   - Force host-RAM Engram offload (`--engram-config '{"placement": "cpu"}'` / `SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1`), with `ulimit -l` / `mlock` soft fallback and `NCCL_P2P_DISABLE=1` auto-retry.
   - Never enable B200 (`sm_100`)-only flags such as `--enable-nvidia-megakernel`.
5. **Troubleshooting Ledger**: Always check [`docs/TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md) first when diagnosing AutoDL network, storage, SGLang, or SM120 issues, and record any new findings there.
