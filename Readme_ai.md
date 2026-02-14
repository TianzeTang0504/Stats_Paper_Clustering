### Use Gemini 2.5 flash to generate classes info

**Prompt:**
    "You are an expert in Statistics and Data Science. "
    "Classify the abstract into exactly one category from the provided list. "
    "If none fit well, output 'other'. "
    'Return STRICT JSON only: {"id": <int>, "class": "<string>"}.'

**Provided list:**
    "Algorithm and Optimization", "Bayesian Statistics", "Deep Learning",
    "Biostatistics", "Nonparametrics", "Regression", "Unsupervised Learning",
    "Bio/Medical Statistics", "Clinical Statistics", "Experimental Design",
    "Hypothesis Testing", "Statistical Inference", "Latent Variable Models",
    "Machine Learning", "Mathematical Statistics", "Time Series Analysis",
    "Survey Sampling"

### Files

- See 'paper_classified_results.xlsx' to get clustering results.
- See 'paper_classified_summary.xlsx' to get detailed summary (there are many sheets).
- See 'class_counts_by_year.html' to get year trend of different classes. You can click different classes to highlight it.