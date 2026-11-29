"""Member 1: quick dataset checks and plots for complaints_processed.csv."""
import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data',default='data/complaints_processed.csv'); ap.add_argument('--out',default='eda_output'); a=ap.parse_args()
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    df=pd.read_csv(a.data)
    if not {'product','narrative'}.issubset(df.columns): raise ValueError('Expected product and narrative columns')
    df['narrative']=df['narrative'].fillna('').astype(str)
    df['word_count']=df.narrative.str.split().str.len()
    print('Shape:',df.shape,'\nMissing values:\n',df.isna().sum(), '\nCategory counts:\n',df.product.value_counts())
    print('\nNarrative word count summary:\n',df.word_count.describe())
    df.product.value_counts().plot(kind='bar',figsize=(9,5),title='Complaints by category')
    plt.ylabel('Number of complaints'); plt.tight_layout(); plt.savefig(out/'category_counts.png',dpi=160); plt.close()
    df.boxplot(column='word_count',by='product',rot=25,figsize=(10,5)); plt.suptitle(''); plt.title('Narrative length by category'); plt.ylabel('Words'); plt.tight_layout(); plt.savefig(out/'narrative_lengths.png',dpi=160); plt.close()
    df.groupby('product').size().rename('count').to_csv(out/'category_counts.csv')
if __name__=='__main__': main()
