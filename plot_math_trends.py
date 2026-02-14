import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os

# Settings
INPUT_FILE = 'math_analysis_results/paper_math_density.xlsx'
OUTPUT_DIR = 'math_analysis_results'
MAJOR_JOURNALS = ['AoS', 'JASA', 'Bka', 'JRSSB']  # Filter for main journals
os.makedirs(OUTPUT_DIR, exist_ok=True)

def plot_trends():
    print(f"Loading {INPUT_FILE}...")
    try:
        df = pd.read_excel(INPUT_FILE)
    except FileNotFoundError:
        print(f"Error: {INPUT_FILE} not found. Please run analyze_math_density.py first.")
        return

    # Filter for major journals
    df_major = df[df['journal'].isin(MAJOR_JOURNALS)].copy()
    
    # Check if we have data
    if df_major.empty:
        print("No data found for major journals.")
        return

    # Set up the plotting style
    sns.set_theme(style="whitegrid")
    
    # --- Plot 1: Combined Math Density by Year and Journal ---
    print("Generating Plot 1: Math Density Trends...")
    plt.figure(figsize=(12, 6))
    
    # Calculate means per year-journal
    data_density = df_major.groupby(['year', 'journal'])['combined_density'].mean().reset_index()
    
    # Convert density to percentage for better readability? Or keep as ratio. Let's keep as ratio but maybe scale x100 in label
    # Actually, keep raw ratio but format axis if needed. The values are small (e.g. 0.009), so maybe *100 is better.
    data_density['combined_density_pct'] = data_density['combined_density'] * 100
    
    sns.lineplot(data=data_density, x='year', y='combined_density_pct', hue='journal', marker='o')
    
    plt.title('Trend of Math Density in Abstracts by Journal (1970s-2010s)', fontsize=15)
    plt.ylabel('Math Density (% of characters)', fontsize=12)
    plt.xlabel('Year', fontsize=12)
    plt.legend(title='Journal')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'trend_math_density_by_journal.png'), dpi=300)
    plt.close()

    # --- Plot 2: Fraction of "Mathy" Papers by Year and Journal ---
    print("Generating Plot 2: Paper Ratio Trends...")
    plt.figure(figsize=(12, 6))
    
    # Calculate ratio of is_math=True
    data_ratio = df_major.groupby(['year', 'journal'])['is_math'].mean().reset_index()
    data_ratio['is_math_pct'] = data_ratio['is_math'] * 100
    
    sns.lineplot(data=data_ratio, x='year', y='is_math_pct', hue='journal', marker='s')
    
    plt.title('Percentage of Abstracts Containing Math Formulas by Journal', fontsize=15)
    plt.ylabel('Papers with Math (%)', fontsize=12)
    plt.xlabel('Year', fontsize=12)
    plt.ylim(0, 100)
    plt.legend(title='Journal')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'trend_math_paper_ratio_by_journal.png'), dpi=300)
    plt.close()
    
    # --- Plot 3: Global Greek vs Formula Density Trend ---
    print("Generating Plot 3: Global Greek vs Formula Trends...")
    plt.figure(figsize=(12, 6))
    
    # Group mainly by year
    data_global = df.groupby('year')[['greek_density', 'formula_density']].mean().reset_index()
    data_global['Greek Density (%)'] = data_global['greek_density'] * 100
    data_global['Formula Density (%)'] = data_global['formula_density'] * 100
    
    # Melt for seaborn
    data_melted = data_global.melt('year', value_vars=['Greek Density (%)', 'Formula Density (%)'], var_name='Type', value_name='Density')
    
    sns.lineplot(data=data_melted, x='year', y='Density', hue='Type', marker='^')
    
    plt.title('Global Trend: Greek Letters vs. Formula Structures', fontsize=15)
    plt.ylabel('Density (% of characters)', fontsize=12)
    plt.xlabel('Year', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'trend_greek_vs_formula.png'), dpi=300)
    plt.close()

    print(f"Plots saved to {OUTPUT_DIR}/")

if __name__ == "__main__":
    plot_trends()
