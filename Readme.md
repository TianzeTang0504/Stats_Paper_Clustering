### 根目录下的文件

- paper_14000.csv: 原始的csv文件
- paper_14000.xlsx: 原始的xlsx文件
- paper_14000_filter.xlsx: 过滤后的xlsx文件

### 脚本文件

- Wordbag.ipynb: 词袋模型分析脚本
- Preprocess_p1.ipynb: 预处理脚本
- Total HC-Stats.ipynb: 总HC-Stats分析脚本
- analyze_math_density.py: 统计摘要中希腊字母和数学公式密度的脚本
    - 输出 (保存在 math_analysis_results 文件夹中):
        - paper_math_density.xlsx: 包含单篇论文详细密度指标
        - math_density_by_year.csv: 按年份聚合的密度统计
        - math_density_by_journal.csv: 按期刊聚合的密度统计
- plot_math_trends.py: 绘制数学趋势可视化图表的脚本
    - 输出 (保存在 math_analysis_results 文件夹中):
        - trend_math_density_by_journal.png: 不同期刊数学符号密度随年份变化趋势图
        - trend_math_paper_ratio_by_journal.png: 不同期刊含数学符号论文占比随年份变化图
        - trend_greek_vs_formula.png: 全局希腊字母与公式结构密度变化对比图

### AI分析文件
- classify_batch_genai_manifest.py
- 相关信息见Readme_ai.md