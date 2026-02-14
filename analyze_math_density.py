import pandas as pd
import re
import numpy as np
import os
from tqdm import tqdm

# Input and Output files
INPUT_FILE = 'paper_14000.xlsx'
OUTPUT_DIR = 'math_analysis_results'
os.makedirs(OUTPUT_DIR, exist_ok=True)

OUTPUT_DETAIL_FILE = os.path.join(OUTPUT_DIR, 'paper_math_density.xlsx')
OUTPUT_YEAR_SUMMARY = os.path.join(OUTPUT_DIR, 'math_density_by_year.csv')
OUTPUT_JOURNAL_SUMMARY = os.path.join(OUTPUT_DIR, 'math_density_by_journal.csv')

# Regex Definitions
# 1. LaTeX Environments: Content between $...$ or $$...$$
REGEX_LATEX_ENV = re.compile(r'\$\$.*?\$\$|\$.*?\$', re.DOTALL)

# 2. Greek Letters
# Unicode range for Greek script
REGEX_GREEK_UNICODE = re.compile(r'[\u0370-\u03FF\u1F00-\u1FFF]')
# LaTeX commands for Greek letters
GREEK_COMMANDS = [
    'alpha', 'beta', 'gamma', 'delta', 'epsilon', 'zeta', 'eta', 'theta', 'iota', 'kappa', 
    'lambda', 'mu', 'nu', 'xi', 'omicron', 'pi', 'rho', 'sigma', 'tau', 'upsilon', 
    'phi', 'chi', 'psi', 'omega',
    'Alpha', 'Beta', 'Gamma', 'Delta', 'Epsilon', 'Zeta', 'Eta', 'Theta', 'Iota', 'Kappa', 
    'Lambda', 'Mu', 'Nu', 'Xi', 'Omicron', 'Pi', 'Rho', 'Sigma', 'Tau', 'Upsilon', 
    'Phi', 'Chi', 'Psi', 'Omega',
    'varepsilon', 'vartheta', 'varpi', 'varrho', 'varsigma', 'varphi'
]
# Matches string like "\alpha" but not "\alphabet"
REGEX_GREEK_LATEX = re.compile(r'\\(' + '|'.join(GREEK_COMMANDS) + r')\b')

# 3. Parenthesized Variables (Single letters or simple comma lists, e.g., (x), (n), (i, j))
# We match parenthesis containing 1-3 typical variable chars (letters/numbers) possibly separated by commas/spaces
REGEX_PARENS_VAR = re.compile(r'\([a-zA-Z0-9\s,]{1,5}\)')

# 4. Explicit Math Operators
# =, >, <, ≥, ≤, ±, ≈, ×, ÷, ≠, ∞, ∂, ∑, ∏, ∫, √, ∈, ⊂, ⊆, ∪, ∩
REGEX_OPERATORS = re.compile(r'[=><≥≤±≈×÷≠∞∂∑∏∫√∈⊂⊆∪∩]')

def calculate_math_metrics(text):
    if not isinstance(text, str) or len(text) == 0:
        return {
            'is_math': False,
            'greek_density': 0.0,
            'formula_density': 0.0,
            'combined_density': 0.0
        }

    n = len(text)
    # Masks to track covered characters (0 = not covered, 1 = covered)
    greek_mask = np.zeros(n, dtype=bool)
    formula_mask = np.zeros(n, dtype=bool)

    # --- 1. Identify Greek Letters ---
    # Unicode matches
    for match in REGEX_GREEK_UNICODE.finditer(text):
        greek_mask[match.start():match.end()] = True
    
    # LaTeX Greek commands
    for match in REGEX_GREEK_LATEX.finditer(text):
        greek_mask[match.start():match.end()] = True

    # --- 2. Identify Formulas/Math ---
    # LaTeX Environments ($...$)
    for match in REGEX_LATEX_ENV.finditer(text):
        formula_mask[match.start():match.end()] = True
    
    # Parenthesized Variables
    for match in REGEX_PARENS_VAR.finditer(text):
        formula_mask[match.start():match.end()] = True
        
    # Operators
    for match in REGEX_OPERATORS.finditer(text):
        formula_mask[match.start():match.end()] = True

    # --- Calculate Metrics ---
    greek_count = np.sum(greek_mask)
    formula_count = np.sum(formula_mask)
    
    # Combined: Logical OR of both masks
    combined_mask = greek_mask | formula_mask
    combined_count = np.sum(combined_mask)
    
    return {
        'is_math': combined_count > 0,
        'greek_density': greek_count / n,
        'formula_density': formula_count / n,
        'combined_density': combined_count / n
    }

def main():
    print(f"Loading {INPUT_FILE}...")
    try:
        df = pd.read_excel(INPUT_FILE)
    except FileNotFoundError:
        print(f"Error: {INPUT_FILE} not found.")
        return

    # Check required columns
    required_cols = ['Paperid', 'title', 'cleaned_abstract', 'year', 'journal']
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        print(f"Warning: Missing columns {missing_cols}. Processing might be incomplete.")
    
    tqdm.pandas(desc="Analyzing Abstracts")
    
    # Apply calculation
    print("Calculating math metrics for each abstract...")
    metrics_df = df['cleaned_abstract'].progress_apply(calculate_math_metrics).apply(pd.Series)
    
    # Concatenate results back to the original dataframe
    result_df = pd.concat([df, metrics_df], axis=1)
    
    # Save detailed per-paper results
    print(f"Saving detailed results to {OUTPUT_DETAIL_FILE}...")
    result_df.to_excel(OUTPUT_DETAIL_FILE, index=False)
    
    # --- Aggregation Analysis ---
    
    # 1. By Year
    if 'year' in df.columns:
        print("Aggregating by Year...")
        year_summary = result_df.groupby('year').agg({
            'Paperid': 'count',
            'is_math': 'mean', # Proportion of papers with any math
            'greek_density': 'mean',
            'formula_density': 'mean',
            'combined_density': 'mean'
        }).rename(columns={'Paperid': 'count', 'is_math': 'math_paper_ratio'})
        
        year_summary.to_csv(OUTPUT_YEAR_SUMMARY)
        print(f"Yearly summary saved to {OUTPUT_YEAR_SUMMARY}")
        
    # 2. By Journal
    if 'journal' in df.columns:
        print("Aggregating by Journal...")
        journal_summary = result_df.groupby('journal').agg({
            'Paperid': 'count',
            'is_math': 'mean',
            'greek_density': 'mean',
            'formula_density': 'mean',
            'combined_density': 'mean'
        }).rename(columns={'Paperid': 'count', 'is_math': 'math_paper_ratio'})
        
        # Sort by combined density to see the most "math-heavy" journals
        journal_summary = journal_summary.sort_values(by='combined_density', ascending=False)
        
        journal_summary.to_csv(OUTPUT_JOURNAL_SUMMARY)
        print(f"Journal summary saved to {OUTPUT_JOURNAL_SUMMARY}")

    print("Done.")

if __name__ == "__main__":
    main()
