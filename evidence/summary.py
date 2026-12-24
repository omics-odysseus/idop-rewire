"""Compute the headline quantities from the source distribution and the evidence tables."""
from pathlib import Path

import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
release = here.parent / 'results'
arms = ['raw','spectral','balanced']


def report():
    timing = pd.read_csv(release/'solver_timing.csv')
    runs = timing.groupby(['dataset','solver']).wall_s.median().groupby('solver').sum()
    splits = pd.read_csv(release/'solver_splits.csv')
    err = splits.groupby(['dataset','split','solver']).score.mean().unstack()[arms]
    performance = pd.DataFrame({
        'elapsed_s': runs, 'time_reduction_pct': 100*(1-runs/runs.raw),
        'peak_MiB': timing.groupby('solver').peak_MiB.max(), 'score': err.mean(),
        'lower_than_raw': err.lt(err.raw, axis=0).sum(),
        'lower_than_zero': err.lt(100).sum()})
    performance.loc['raw','lower_than_raw'] = np.nan
    print('Performance\n', performance.loc[arms].round(3).to_string())

    metrics = ['score', 'cosine', 'norm_ratio', 'fixed_score']
    paired = splits.groupby(['dataset', 'split', 'solver'])[metrics].mean()
    print('Equal-weight split means')
    print(paired.groupby('solver').mean().loc[arms].round(6).to_string())
    print('Error by series')
    print(err.groupby('dataset').mean().round(3).to_string())

    five = pd.read_csv(here/'mechanism_groups.csv')
    five = five[(five.noise>0) & (five.truth!='unchanged')].copy()
    five['hits'] = five.correct_pct * five.trials / 100
    by_kind = five.groupby(['arm','truth'])[['hits','trials']].sum()
    rates = 100*by_kind.hits/by_kind.trials
    print('Recovery (%)\n',rates.unstack('arm')[arms].round(3))
    print('Equal-weight mean\n',rates.groupby('arm').mean().round(3))
    signs = pd.read_csv(here/'signs.csv')
    same = np.where(signs.sign.isin(['++','--']), 'same','opposite')
    group = signs.groupby(['solver',same])[['hits','trials']].sum()
    print('Both signs correct (%)\n',(100*group.hits/group.trials).unstack().round(3))

    target = pd.read_csv(here/'target_profiles.csv')
    parts = ['strength','balance','shape','source','polarity']
    print('Maximum five-term discrepancy',abs(target[parts].sum(axis=1)-target.total).max())
    src = target[target.arm=='spectral']
    both = pd.concat([src.loc[src[g+'_degree']>1, ['dataset',g+'_effective_dim']].rename(
                      columns={g+'_effective_dim':'d'}) for g in ('ref','case')])
    print('Median effective dimension\n', both.groupby('dataset').d.median().round(5))
    case = target[target.dataset == 'GSE181919']
    top = case.loc[case.groupby('arm').total.idxmax(), ['arm', 'target', 'dominant']]
    print('GSE181919, largest target discrepancy')
    print(top.to_string(index=False))
    gene = case[case.target == 'KRT6A'].copy()
    gene['source_pct'] = 100 * gene.source / gene.total
    print('KRT6A, active inputs and source share')
    print(gene[['arm','n_ref','n_case','n_shared','source_pct']].round(2).to_string(index=False))

    paths = pd.read_csv(here/'path_layers.csv')
    print('Total layer peaks\n',paths.loc[paths.layer=='total',
          ['dataset','arm','peak_b1','peak_b2']].to_string(index=False))


if __name__ == '__main__':
    report()
