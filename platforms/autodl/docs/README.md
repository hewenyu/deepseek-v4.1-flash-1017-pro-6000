# 文档目录导航

本目录存放 `DeepSeek-V4.1-Flash-1017` 在 AutoDL 平台两阶段无 Docker 部署的全部架构设计、标准操作手册（SOP）与排障台账。

---

## 文档结构与职责划分

| 文档 | 职责 | 适用读者 |
|---|---|---|
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | 目标硬件规格、三盘隔离与系统盘镜像布局、Host-RAM Engram 策略与 `sm_120` 无 Docker 补丁设计 | 运维 / 开发者 / AI Agent |
| [`STAGE1-DOWNLOAD.md`](STAGE1-DOWNLOAD.md) | 阶段一标准操作手册：CPU 无卡机体检、缓存隔离、断点续传下载、实时监控与验收门禁 | 阶段一执行人 / AI Agent |
| [`STAGE2-DEPLOY.md`](STAGE2-DEPLOY.md) | 阶段二标准操作手册：4×RTX PRO 6000 `/opt/dsv41-venv` 构建、AutoDL 保存镜像、SGLang 6008 起服与三协议/视觉/测速验收 | 阶段二执行人 / AI Agent |
| [`TROUBLESHOOTING.md`](TROUBLESHOOTING.md) | AutoDL 实测下载对比基准与标准化故障台账（`INC-01` ~ `INC-16`：现象/根因/解法/验证） | 排障 / 复现 / AI Agent |

## 推荐阅读顺序

1. **首次部署 / 人工运维**：[`ARCHITECTURE.md`](ARCHITECTURE.md) → [`STAGE1-DOWNLOAD.md`](STAGE1-DOWNLOAD.md) → [`STAGE2-DEPLOY.md`](STAGE2-DEPLOY.md)，遇错查 [`TROUBLESHOOTING.md`](TROUBLESHOOTING.md)。
2. **AI Coding Agent（Claude Code / Codex / Antigravity）**：先读根目录 [`AGENTS.md`](../../../AGENTS.md)（或 [`CLAUDE.md`](../../../CLAUDE.md)），再按当前阶段读取对应 SOP 与 [`TROUBLESHOOTING.md`](TROUBLESHOOTING.md)。
