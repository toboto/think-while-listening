# think-while-listening

AI 助手处理本项目时请先读本文件；交流一律使用中文。

## 项目性质

这是一个**科研项目**（边听边想的全双工语音模型），不是产品代码库。核心材料是文档、计划、文献与实验代码。研究背景与结论以 `docs/blueprint/research-blueprint.html` 为准，历史脉络见 `docs/00-research-recap.md`。

## 目录约定

- `docs/`：研究笔记、分析、蓝图与讲义的源文件。带日期的 markdown 是当时的结论快照，**不要回头修改**，有新结论就新增文件并在 recap 里追加一段。
- `docs/blueprint/`、`docs/lectures/`：线上 Artifact 的源文件。更新页面时先改本地文件，再用 Artifact 工具**传 `url` 参数**回写原地址（地址在 README 表格里），不要新开 URL。
- `plan/phases.md`：分阶段实验计划与勾选清单；完成一项就勾掉并写一行结果。
- `papers/reading-list.md`：文献清单；新读的论文先加进这里再引用。
- `experiments/`：实验代码。数据、音频、模型权重、训练输出一律不入库（见 `.gitignore`）。

## 写作规范（讲义与蓝图沿用）

1. 公式出现时逐变量标注物理意义与维度（`.formula` + `.dims` 块），贯穿案例沿用「请问这款车衣多少钱？」；
2. 主线只讲「作用 + 原理概述」，复杂细节进《LLM 部件手册》词条；
3. 缩写首次出现处给英文全称与中文名；
4. 文末维护「名词释义与出处」表，每个名词带原始论文链接；
5. 数字必须出自所引论文或官方资料，未核实的标「待确认」。

## 与其他仓库的边界

本项目的材料不写回 `realtime-customer-service` 或 `duplex-voice-agent`；那两边只保留指向本仓库的链接。反向亦然：产品代码不放进这里。
