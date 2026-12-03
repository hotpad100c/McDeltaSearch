# McDeltaSearch：mcdelta 版本变更检索

用自然语言检索 [Fallen-Breath/mcdelta](https://github.com/Fallen-Breath/mcdelta) 中 Minecraft 19w36a → 26.4-pre-3 的全部版本变更分析（455 个版本，9923 条变更）。

数据对应 mcdelta 提交 `7838290`（2026-12-02）。

## 数据更新

GitHub Actions 每天检查一次上游（UTC 19:23，北京时间 03:23）（`.github/workflows/update-data.yml`），也可以在 Actions 页面手动运行。上游有新提交时，`build/update.py` 重新解析全部报告，只为新增或改动的条目计算向量，然后提交 `site/` 和本文件里的版本信息。

本地运行：

```bash
MCDELTA_REPO=<mcdelta 克隆路径> BGE_MODEL_DIR=<bge-small-zh-v1.5 模型目录> python3 build/update.py
```

## 许可

- 代码：MIT，见 `LICENSE`。下列数据与模型权重保持各自的许可。
- 报告数据：Fallen-Breath/mcdelta，WTFPL。
- 术语表：TechMC Glossary，MIT。
- 模型：bge-small-zh-v1.5（BAAI），MIT。
