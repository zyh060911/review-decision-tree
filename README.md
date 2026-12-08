# 决策树影评情感分类

人工智能导论课程实验：用决策树完成影评情感分类。仅使用 Python 标准库，不涉及神经网络或深度学习。
决策树核心函数与教学数据来自课程工程（Apache-2.0），来源与改动见 `NOTICE.md`。

## 运行
```bash
python experiment.py
python -m unittest -v
python experiment.py --text "配乐 动听 情节 拖沓"
```

运行后打开 results/dashboard.html 查看结果。详细指标、逐条预测及日志均在 results 中。
数据：18 条训练、6 条留出，固定划分，词表仅从训练集生成。深度 3 为课堂默认值。
深度 3 训练准确率 88.89%，留出 6/6 正确。小样本教学结果不能代表真实影评效果。
核心代码及数据来自课程 Apache-2.0 工程，见 NOTICE.md 和 LICENSE。
screenshots 包含课程网页截图 playground-depth3.jpg 和本机终端运行截图 local-run.png。

## 提交说明
- 仓库地址：发布后填入 `https://github.com/<用户名>/review-decision-tree`，并同步写入课程实验报告首页。
- 提交前确认 `results/` 与 `screenshots/` 已包含运行日志、结果页面和两张截图。
- 实验报告另见上级目录的 `25051103_AI_course_report_润色版.docx`。
