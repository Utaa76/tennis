"""
lgbmtennis.py — Pipeline complet avec Walk-Forward Validation
=============================================================
Walk-forward : à chaque itération, on entraîne sur N années
et on teste sur l'année suivante → performance VRAIMENT hors-sample
sur toute la période historique disponible.

Structure :
  1. Lecture données
  2. Build dataset online
  3. Walk-forward validation (2017–2024, 1 an de test par iter)
  4. Modèle final (train sur tout sauf test set)
  5. Métriques classiques + calibration
  6. Simulations test set (2025+)
  7. Résumé décisionnel basé sur le walk-forward
"""

import glob
import pandas as pd
import numpy as np
import joblib
import random
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns

from collections import defaultdict, deque
from scipy.special import logit
from scipy.optimize import minimize_scalar
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score, log_loss, brier_score_loss, roc_auc_score
)

seed = 20
random.seed(seed)
np.random.seed(seed)

# ══════════════════════════════════════════════════════════════════════
# CONFIGURATION CENTRALE
# ══════════════════════════════════════════════════════════════════════
CFG = {
    # Splits modèle final
    'train_start': '2016-01-01',
    'train_end':   '2023-01-01',
    'val_start':   '2023-01-01',
    'val_end':     '2025-01-01',
    'test_start':  '2025-01-01',

    # Walk-forward : première année de test, dernière année de test
    'wf_first_test_year': 2018,   # train = tout avant | test = cette année
    'wf_last_test_year':  2024,   # inclus
    'wf_min_train_years': 2,      # min d'années pour démarrer

    # Stratégie validée
    'series_ok':  ['ATP250', 'ATP500'],
    'cote_min':   1.4,
    'cote_max':   2,
    'min_edge':   0.04,
    'min_ev':     0.02,

    # Kelly
    'kelly_fraction': 0.25,
    'max_bet_pct':    0.05,
    'min_stake':      0.5,
    'bankroll_init':  100.0,

    # Bootstrap
    'bootstrap_n': 2000,
}

# ══════════════════════════════════════════════════════════════════════
# 1. LECTURE DES DONNÉES
# ══════════════════════════════════════════════════════════════════════
print("Reading CSV files...")
csv_files = glob.glob("data/*.csv")
df_list   = [pd.read_csv(f, sep=";", encoding="latin1") for f in csv_files]
df        = pd.concat(df_list, ignore_index=True)
df['Date'] = pd.to_datetime(df['Date'], errors='coerce', dayfirst=True)
df = df.sort_values(by="Date").reset_index(drop=True)
print(f"  Total matchs bruts : {len(df)}")

# ══════════════════════════════════════════════════════════════════════
# 2. BUILD DATASET ONLINE (une seule fois sur toutes les données)
# ══════════════════════════════════════════════════════════════════════
SURFACES   = ['clay', 'grass', 'hard', 'carpet']
SERIES_ALL = ['Grand Slam', 'Masters 1000', 'ATP500', 'ATP250',
              'WTA250', 'WTA500', 'WTA1000']

def default_stats():
    return {
        'elo': 1500, 'winrate': 0.5, 'wrlast50': 0.5, 'wrlast100': 0.5,
        'wrlast5': 0.5, 'rank': 999, 'pts': 0,
        'recent_decider_rate': 0.5,
        'last_match_date': None, 'sets_last_match': 2,
        **{f'elo_{s}':          1500 for s in SURFACES},
        **{f'mean_{s}':          0.5 for s in SURFACES},
        **{f'winrate_tourn_{s}': 0.5 for s in SERIES_ALL},
    }

def get_k(series, round_name):
    base = {'Grand Slam': 45, 'Masters 1000': 35, 'ATP500': 30, 'ATP250': 25, 'WTA1000': 35, 'WTA500': 30, 'WTA250': 25}
    k    = base.get(series, 25)
    return k * 1.2 if round_name == 'The Final' else k

def build_match_dataset_online(df_matches, recent_n=50, seed=42):
    df_matches = df_matches.sort_values('Date').reset_index(drop=True)
    pstats = {}
    wins=defaultdict(int); games=defaultdict(int)
    sw=defaultdict(int);   sg=defaultdict(int)
    tw=defaultdict(int);   tg=defaultdict(int)
    l5  =defaultdict(lambda: deque(maxlen=5))
    l50 =defaultdict(lambda: deque(maxlen=recent_n))
    l100=defaultdict(lambda: deque(maxlen=recent_n*2))
    rdec=defaultdict(lambda: deque(maxlen=recent_n))
    mdates=defaultdict(list)
    h2h=defaultdict(int); h2hs=defaultdict(int)

    TL = {"Grand Slam":4,"Masters 1000":3,"ATP500":2,"ATP250":1,
          "WTA250":1,"WTA500":2,"WTA1000":3}
    RL = {'1st Round':1,'2nd Round':2,'3rd Round':3,'4th Round':4,
          'Quarterfinals':5,'Semifinals':6,'The Final':7}

    records = []
    random.seed(seed)

    for _, row in df_matches.iterrows():
        A, B     = row['Winner'], row['Loser']
        odda     = float(str(row.get('AvgW', np.nan)).replace(',', '.'))
        oddb     = float(str(row.get('AvgL', np.nan)).replace(',', '.'))
        ra, rb   = row['WRank'], row['LRank']
        pa, pb   = row['WPts'],  row['LPts']
        surf     = row['Surface'].lower()
        series   = row.get('Series', 'ATP250')
        rnd      = row.get('Round',  '1st Round')
        date     = row['Date']
        wsets    = row.get('Wsets', np.nan)
        lsets    = row.get('Lsets', np.nan)
        tot_sets = (wsets+lsets) if (not np.isnan(wsets) and not np.isnan(lsets)) else 3

        sA = pstats.get(A, default_stats()).copy()
        sB = pstats.get(B, default_stats()).copy()

        if random.random() < 0.5:
            A,B=B,A; sA,sB=sB,sA; odda,oddb=oddb,odda
            ra,rb=rb,ra; pa,pb=pb,pa; target=0
        else:
            target=1

        th  = h2h[(A,B)] + h2h[(B,A)]
        hd  = (h2h[(A,B)]-h2h[(B,A)])/th if th else 0
        ths = h2hs[(A,B,surf)] + h2hs[(B,A,surf)]
        hsd = (h2hs[(A,B,surf)]-h2hs[(B,A,surf)])/ths if ths else 0

        rA = min((date-sA['last_match_date']).days,30) if sA['last_match_date'] else 14
        rB = min((date-sB['last_match_date']).days,30) if sB['last_match_date'] else 14
        m7A = sum(1 for d in mdates[A] if (date-d).days<=7)
        m7B = sum(1 for d in mdates[B] if (date-d).days<=7)

        inv = (1/odda+1/oddb) if odda>0 and oddb>0 else np.nan
        imp = (1/odda)/inv if (inv and not np.isnan(inv)) else np.nan

        records.append({
            'elo_diff':             sA['elo']           - sB['elo'],
            'elo_surface_diff':     sA[f'elo_{surf}']   - sB[f'elo_{surf}'],
            'winrate_diff':         sA['winrate']        - sB['winrate'],
            'surface_winrate_diff': sA[f'mean_{surf}']  - sB[f'mean_{surf}'],
            'wrlast5_diff':         sA['wrlast5']        - sB['wrlast5'],
            'wrlast50_diff':        sA['wrlast50']       - sB['wrlast50'],
            'wrlast100_diff':       sA['wrlast100']      - sB['wrlast100'],
            'recent_decider_diff':  sA['recent_decider_rate'] - sB['recent_decider_rate'],
            'rest_days_diff':       rA - rB,
            'sets_last_match_diff': sA['sets_last_match'] - sB['sets_last_match'],
            'matches_7d_diff':      m7A - m7B,
            'tournament_winrate_diff': (
                sA.get(f'winrate_tourn_{series}', 0.5) -
                sB.get(f'winrate_tourn_{series}', 0.5)
            ),
            'h2h_diff':            hd,
            'h2h_surface_diff':    hsd,
            'odds-ratio': np.log(oddb/odda)*5 if odda>0 and oddb>0 else 0,
            'level': TL.get(series, 1),
            'round': RL.get(rnd, 1),
            'rank_diff': ra - rb,
            'pts_diff':  pa - pb,
            'OddA': odda, 'OddB': oddb, 'implied_pA': imp,
            'target': target,
            'PlayerA': A, 'PlayerB': B,
            'Date': date, 'Surface': surf, 'Series': series,
            'Winner': row['Winner'], 'Loser': row['Loser']
        })

        k = get_k(series, rnd)
        rA_r=target; rB_r=1-target
        eA  = 1/(1+10**((sB['elo']-sA['elo'])/400))
        neA = sA['elo']+k*(rA_r-eA); neB=sB['elo']+k*(rB_r-(1-eA))
        esA = 1/(1+10**((sB[f'elo_{surf}']-sA[f'elo_{surf}'])/400))
        nsA = sA[f'elo_{surf}']+k*(rA_r-esA)
        nsB = sB[f'elo_{surf}']+k*(rB_r-(1-esA))

        for pl,s,ne,nes,res,rank,pts in [
            (A,sA,neA,nsA,rA_r,ra,pa),(B,sB,neB,nsB,rB_r,rb,pb)
        ]:
            wins[pl]+=res; games[pl]+=1
            sw[(pl,surf)]+=res; sg[(pl,surf)]+=1
            tw[(pl,series)]+=res; tg[(pl,series)]+=1
            l5[pl].append(res); l50[pl].append(res); l100[pl].append(res)
            rdec[pl].append(1 if res else 0)
            mdates[pl].append(date)
            pstats[pl] = {
                **s, 'elo':ne, f'elo_{surf}':nes,
                f'mean_{surf}':         sw[(pl,surf)]/sg[(pl,surf)],
                f'winrate_tourn_{series}': tw[(pl,series)]/tg[(pl,series)],
                'wrlast5':   np.mean(l5[pl])   if l5[pl]   else 0.5,
                'wrlast50':  np.mean(l50[pl])  if l50[pl]  else 0.5,
                'wrlast100': np.mean(l100[pl]) if l100[pl] else 0.5,
                'winrate':   wins[pl]/games[pl],
                'recent_decider_rate': np.mean(rdec[pl]) if rdec[pl] else 0.5,
                'rank':rank,'pts':pts,
                'last_match_date':date,
                'sets_last_match':tot_sets,
            }

        wk=A if A==row['Winner'] else B
        lk=B if A==row['Winner'] else A
        h2h[(wk,lk)]+=1; h2hs[(wk,lk,surf)]+=1

    return pd.DataFrame(records), pstats, h2h, h2hs


print("Building match dataset (full history)...")
match_df, player_stats_final, h2h, h2h_surface = build_match_dataset_online(df)
match_df = match_df.dropna().reset_index(drop=True)
match_df['year'] = match_df['Date'].dt.year
print(f"  Dataset : {len(match_df)} matchs  "
      f"({match_df['year'].min()}–{match_df['year'].max()})")

FEATURES = [
    'elo_diff','elo_surface_diff','winrate_diff','surface_winrate_diff',
    'wrlast5_diff','wrlast50_diff','wrlast100_diff','recent_decider_diff',
    'rest_days_diff','sets_last_match_diff','matches_7d_diff',
    'tournament_winrate_diff',
    'h2h_diff','h2h_surface_diff',
    'odds-ratio','level','round','rank_diff','pts_diff'
]

LGBM_P = dict(
    n_estimators=1000, learning_rate=0.02, max_depth=4,
    subsample=0.8, colsample_bytree=0.8, min_child_samples=50,
    min_split_gain=0.01, reg_alpha=1.0, reg_lambda=1.0,
    random_state=seed, objective="binary", metric="binary_logloss",
    verbose=-1
)

def fit_platt(p_raw, y):
    lr = LogisticRegression(C=1.0)
    lr.fit(logit(np.clip(p_raw,1e-6,1-1e-6)).reshape(-1,1), y)
    return lr

def apply_platt(lr, p_raw):
    return lr.predict_proba(
        logit(np.clip(p_raw,1e-6,1-1e-6)).reshape(-1,1))[:,1]

def simulate(p_arr, df_test, label,
             series_filter=None, cote_range=None,
             min_edge=CFG['min_edge'], min_ev=CFG['min_ev'],
             kf=CFG['kelly_fraction'], max_pct=CFG['max_bet_pct'],
             bankroll_init=CFG['bankroll_init'], verbose=True):
    bankroll = bankroll_init
    results  = []
    for i, row in df_test.iterrows():
        p_A=p_arr[i]; p_B=1-p_A
        oA,oB=row['OddA'],row['OddB']
        if np.isnan(oA) or np.isnan(oB) or oA<=1 or oB<=1:
            continue
        if series_filter and row.get('Series','') not in series_filter:
            continue
        inv=1/oA+1/oB
        ipA=(1/oA)/inv; ipB=(1/oB)/inv
        eA=p_A-ipA; eB=p_B-ipB
        if eA>=eB and eA>=min_edge:
            p,odd,bet,edge,ip=p_A,oA,row['PlayerA'],eA,ipA
        elif eB>eA and eB>=min_edge:
            p,odd,bet,edge,ip=p_B,oB,row['PlayerB'],eB,ipB
        else:
            continue
        if cote_range and not (cote_range[0]<=odd<=cote_range[1]):
            continue
        ev=p*(odd-1)-(1-p)
        if ev<min_ev:
            continue
        kelly=(p*(odd-1)-(1-p))/(odd-1)
        stake=min(kelly*kf,max_pct)*bankroll
        if stake<CFG['min_stake']:
            continue
        won=(bet==row['Winner'])
        gain=(odd-1)*stake if won else -stake
        bankroll+=gain
        results.append({
            'Date':row['Date'],'bet':bet,
            'surface':row['Surface'],'series':row.get('Series',''),
            'month':row['Date'].month,'quarter':(row['Date'].month-1)//3+1,
            'year':row['Date'].year,
            'proba':p,'impl_prob':ip,'edge':edge,
            'cote':odd,'ev':ev,'stake':stake,
            'gain':gain,'won':int(won),'bankroll':bankroll
        })
    df_r = pd.DataFrame(results)
    if verbose and len(df_r)>0:
        n=len(df_r); wr=df_r['won'].mean()
        st=df_r['stake'].sum(); pr=df_r['gain'].sum()
        roi=pr/st if st>0 else 0
        sh=(df_r['gain'].mean()/df_r['gain'].std()*np.sqrt(n)
            if df_r['gain'].std()>0 else 0)
        ec=abs(wr-df_r['proba'].mean())
        print(f"\n  [{label}]")
        print(f"    Paris  : {n} / {len(df_test)}"
              f"  Win rate : {wr:.2%} (prédit {df_r['proba'].mean():.2%})"
              f"  écart cal : {ec:.2%}")
        print(f"    Misé   : {st:.2f}  Profit : {pr:+.2f}  Yield : {roi:+.2%}")
        print(f"    Sharpe : {sh:.2f}  Bankroll finale : {bankroll:.2f}")
    elif verbose:
        print(f"\n  [{label}] Aucun pari.")
    return df_r

# ══════════════════════════════════════════════════════════════════════
# 3. WALK-FORWARD VALIDATION
#    Pour chaque année Y de test (2018→2024) :
#      - Train  : toutes les données avant Y
#      - Val    : Y-1  (pour calibration Platt)
#      - Test   : Y    (hors-sample réel)
#    Les paris de chaque année sont agrégés → performance vraiment OOS
# ══════════════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("  WALK-FORWARD VALIDATION")
print("="*65)

wf_years    = range(CFG['wf_first_test_year'], CFG['wf_last_test_year']+1)
wf_all_bets = []   # tous les paris OOS agrégés
wf_summary  = []   # résumé par année

cr = (CFG['cote_min'], CFG['cote_max'])
sf = CFG['series_ok']

for test_year in wf_years:
    val_year  = test_year - 1
    train_end = f'{val_year}-01-01'
    val_start = f'{val_year}-01-01'
    val_end   = f'{test_year}-01-01'
    test_start= f'{test_year}-01-01'
    test_end  = f'{test_year+1}-01-01'

    mtr = match_df[match_df['Date'] <  val_start]
    mva = match_df[(match_df['Date']>= val_start) & (match_df['Date']< val_end)]
    mte = match_df[(match_df['Date']>= test_start)& (match_df['Date']< test_end)].reset_index(drop=True)

    if len(mtr) < 500 or len(mva) < 100 or len(mte) < 50:
        print(f"  {test_year} — données insuffisantes, skip")
        continue

    # Entraînement
    mdl = LGBMClassifier(**LGBM_P)
    mdl.fit(mtr[FEATURES], mtr['target'])

    # Calibration Platt sur val
    p_va = mdl.predict_proba(mva[FEATURES])[:,1]
    plt_mdl = fit_platt(p_va, mva['target'].values)

    # Prédiction test
    p_te_raw = mdl.predict_proba(mte[FEATURES])[:,1]
    p_te     = apply_platt(plt_mdl, p_te_raw)

    # AUC pour info
    auc = roc_auc_score(mte['target'], p_te)

    # Simulation avec filtre combiné
    df_r = simulate(p_te, mte, f"{test_year}",
                    series_filter=sf, cote_range=cr, verbose=False)

    n   = len(df_r)
    wr  = df_r['won'].mean()  if n>0 else np.nan
    yld = df_r['gain'].sum()/df_r['stake'].sum() if (n>0 and df_r['stake'].sum()>0) else np.nan
    prf = df_r['gain'].sum() if n>0 else 0

    print(f"  {test_year}  train={len(mtr):>5}  val={len(mva):>4}  test={len(mte):>4}"
          f"  AUC={auc:.3f}"
          f"  paris={n:>3}"
          f"  wr={wr:.1%}" if not np.isnan(wr) else
          f"  {test_year}  paris={n}", end="")
    print(f"  yield={yld:+.1%}" if not np.isnan(yld) else "  yield=n/a", end="")
    print(f"  profit={prf:+.2f}")

    # Stocker les paris OOS pour agrégation
    if n > 0:
        wf_all_bets.append(df_r)

    wf_summary.append({
        'year': test_year,
        'n_train': len(mtr), 'n_val': len(mva), 'n_test': len(mte),
        'auc': auc, 'n_bets': n,
        'win_rate': wr, 'yield': yld, 'profit': prf
    })

# ── Agrégation de tous les paris OOS ─────────────────────────────────
df_wf   = pd.concat(wf_all_bets, ignore_index=True) if wf_all_bets else pd.DataFrame()
df_wfsum = pd.DataFrame(wf_summary)

print(f"\n--- Résultats agrégés walk-forward ({wf_years[0]}–{wf_years[-1]}) ---")

if len(df_wf) > 0:
    n_wf    = len(df_wf)
    wr_wf   = df_wf['won'].mean()
    st_wf   = df_wf['stake'].sum()
    pr_wf   = df_wf['gain'].sum()
    yld_wf  = pr_wf / st_wf
    sh_wf   = (df_wf['gain'].mean()/df_wf['gain'].std()*np.sqrt(n_wf)
               if df_wf['gain'].std()>0 else 0)
    ec_wf   = abs(wr_wf - df_wf['proba'].mean())

    print(f"  Paris total   : {n_wf}")
    print(f"  Win rate      : {wr_wf:.2%}  (prédit {df_wf['proba'].mean():.2%})"
          f"  écart cal : {ec_wf:.2%}")
    print(f"  Total misé    : {st_wf:.2f}")
    print(f"  Profit total  : {pr_wf:+.2f}")
    print(f"  Yield global  : {yld_wf:+.2%}")
    print(f"  Sharpe        : {sh_wf:.2f}")

    n_pos = (df_wfsum['yield'].dropna() > 0).sum()
    n_tot = df_wfsum['yield'].dropna().count()
    print(f"  Années positives : {n_pos}/{n_tot}")

    # Bootstrap IC sur les paris OOS
    print(f"\n  Bootstrap IC ({CFG['bootstrap_n']} itérations)...")
    gains_wf  = df_wf['gain'].values
    stakes_wf = df_wf['stake'].values
    rng       = np.random.default_rng(seed)
    boot_wf   = []
    for _ in range(CFG['bootstrap_n']):
        idx = rng.integers(0, n_wf, size=n_wf)
        boot_wf.append(gains_wf[idx].sum() / stakes_wf[idx].sum())
    boot_wf = np.array(boot_wf)
    ci_lo, ci_hi = np.percentile(boot_wf, [2.5, 97.5])
    pval = (boot_wf <= 0).mean()

    print(f"  Yield médian  : {np.median(boot_wf):+.2%}")
    print(f"  IC 95%        : [{ci_lo:+.2%} ; {ci_hi:+.2%}]")
    print(f"  p-value       : {pval:.3f}", end="  ")
    if pval < 0.05:   print("✓ Significatif à 5%")
    elif pval < 0.10: print("~ Tendance à 10%")
    else:             print("✗ Non significatif")

    # Saisonnalité OOS
    seas_wf = df_wf.groupby('quarter').apply(
        lambda g: pd.Series({
            'n':     len(g),
            'yield': g['gain'].sum()/g['stake'].sum()
        })
    ).round(3)
    seas_wf.index = seas_wf.index.map(
        {1:'Q1 Jan-Mar',2:'Q2 Apr-Jun',3:'Q3 Jul-Sep',4:'Q4 Oct-Dec'})
    print(f"\n  Saisonnalité OOS :")
    print(seas_wf.to_string())

else:
    print("  Aucun paris OOS collecté.")
    yld_wf = 0; ci_lo = 0; ci_hi = 0; pval = 1

# ══════════════════════════════════════════════════════════════════════
# 4. MODÈLE FINAL (train 2016–2022, val 2023–2024, test 2025+)
# ══════════════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("  MODÈLE FINAL — entraînement")
print("="*65)

mtr_f = match_df[(match_df['Date']>=CFG['train_start']) &
                  (match_df['Date']< CFG['train_end'])]
mva_f = match_df[(match_df['Date']>=CFG['val_start']) &
                  (match_df['Date']< CFG['val_end'])]
mte_f = match_df[match_df['Date']>=CFG['test_start']].reset_index(drop=True)

print(f"  Train : {len(mtr_f)}  Val : {len(mva_f)}  Test : {len(mte_f)}")

model = LGBMClassifier(**LGBM_P)
model.fit(mtr_f[FEATURES], mtr_f['target'])

p_va_f   = model.predict_proba(mva_f[FEATURES])[:,1]
platt    = fit_platt(p_va_f, mva_f['target'].values)
p_te_raw = model.predict_proba(mte_f[FEATURES])[:,1]
p_te     = apply_platt(platt, p_te_raw)

# Métriques test
auc_te  = roc_auc_score(mte_f['target'], p_te)
brier_te= brier_score_loss(mte_f['target'], p_te)
acc_te  = accuracy_score(mte_f['target'], (p_te>0.5).astype(int))
print(f"  Test : AUC={auc_te:.3f}  Brier={brier_te:.3f}  Acc={acc_te:.3f}")

# Feature importances
fi = pd.DataFrame({'Feature':FEATURES,'Importance':model.feature_importances_})
fi = fi.sort_values('Importance', ascending=False)
print(f"\n  Feature importances (top 10) :")
print(fi.head(10).to_string(index=False))

# ══════════════════════════════════════════════════════════════════════
# 5. SIMULATIONS TEST SET (2025+)
# ══════════════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("  SIMULATIONS TEST SET (2025+)")
print("="*65)

sims = {
    'Sans filtre':      simulate(p_te, mte_f, "Sans filtre"),
    'Filtre cote':      simulate(p_te, mte_f, "Filtre cote 1.5-1.8", cote_range=cr),
    'Filtre series':    simulate(p_te, mte_f, "Filtre ATP250/500",   series_filter=sf),
    'Filtre combiné':   simulate(p_te, mte_f, "Filtre combiné",
                                 series_filter=sf, cote_range=cr),
}

best_lbl = max(sims, key=lambda k: sims[k]['gain'].sum() if len(sims[k])>0 else -np.inf)
df_best  = sims[best_lbl]
print(f"\n  => Meilleur filtre test : {best_lbl}")

# Diagnostics test set
if len(df_best) > 0:
    print(f"\n--- Diagnostics test set : {best_lbl} ---")

    def diag(df, col, bins=None):
        d = df.copy()
        if bins: d['_b']=pd.cut(d[col],bins=bins); col='_b'
        return d.groupby(col,observed=True).apply(
            lambda g: pd.Series({
                'n':g['won'].count(), 'wr':g['won'].mean(),
                'pred':g['proba'].mean(),
                'yield':g['gain'].sum()/g['stake'].sum() if g['stake'].sum()>0 else np.nan
            })
        ).round(3)

    print("\nYield par tranche de cote :")
    print(diag(df_best,'cote',[1,1.5,1.8,2.2,3.0,10]).to_string())
    print("\nYield par surface :")
    print(diag(df_best,'surface').to_string())
    print("\nYield par niveau de tournoi :")
    print(diag(df_best,'series').to_string())
    print("\nYield par trimestre :")
    print(diag(df_best,'quarter').to_string())

# ══════════════════════════════════════════════════════════════════════
# 6. GRAPHIQUES
# ══════════════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(18, 14))
gs  = fig.add_gridspec(3, 3, hspace=0.45, wspace=0.35)

# ── Walk-forward : yield annuel OOS ───────────────────────────────────
ax1 = fig.add_subplot(gs[0, :2])
if len(df_wfsum) > 0:
    yld_vals = df_wfsum['yield'].fillna(0).values
    yrs      = df_wfsum['year'].values
    colors   = ['green' if v>0 else 'red' for v in yld_vals]
    bars     = ax1.bar(yrs.astype(str), yld_vals*100, color=colors, edgecolor='white')
    for bar, val in zip(bars, yld_vals):
        if not np.isnan(val):
            ax1.text(bar.get_x()+bar.get_width()/2,
                     bar.get_height()+(0.5 if val>=0 else -1.5),
                     f'{val:.1%}', ha='center', va='bottom', fontsize=8)
    ax1.axhline(0, color='gray', linestyle='--', alpha=0.7)
    # Ligne yield moyen OOS
    if len(df_wf)>0:
        ax1.axhline(yld_wf*100, color='steelblue', linestyle='-.',
                    label=f'Yield moyen OOS : {yld_wf:.1%}')
    ax1.set_title("Walk-Forward — Yield annuel (données VRAIMENT hors-sample)")
    ax1.set_xlabel("Année de test"); ax1.set_ylabel("Yield (%)")
    ax1.legend(fontsize=9); ax1.grid(axis='y', alpha=0.4)
    # Annoter nombre de paris
    for i, (yr, row_s) in enumerate(df_wfsum.iterrows()):
        ax1.text(i, -3, f"n={int(row_s['n_bets'])}", ha='center',
                 va='top', fontsize=7, color='gray')

# ── Walk-forward : bankroll cumulée OOS ──────────────────────────────
ax2 = fig.add_subplot(gs[0, 2])
if len(df_wf) > 0:
    # Recalculer la bankroll cumulée sur toute la séquence OOS
    bk = CFG['bankroll_init']
    bk_vals = [bk]
    for g in df_wf['gain'].values:
        bk += g
        bk_vals.append(bk)
    ax2.plot(bk_vals, color='darkgreen', linewidth=1.5)
    ax2.axhline(CFG['bankroll_init'], color='gray', linestyle='--', alpha=0.6)
    ax2.set_title("Bankroll cumulée\n(walk-forward OOS)")
    ax2.set_xlabel("Paris"); ax2.set_ylabel("Bankroll (€)")
    ax2.grid(True)
    ax2.yaxis.set_major_formatter(mtick.FormatStrFormatter('%.0f€'))

# ── Bootstrap IC — walk-forward ───────────────────────────────────────
ax3 = fig.add_subplot(gs[1, 0])
if len(df_wf) > 0:
    ax3.hist(boot_wf*100, bins=50, color='steelblue', edgecolor='white', alpha=0.8)
    ax3.axvline(0,     color='red',    linestyle='--', label='Yield=0')
    ax3.axvline(ci_lo*100, color='orange', linestyle=':',
                label=f'IC 95% [{ci_lo:.1%};{ci_hi:.1%}]')
    ax3.axvline(ci_hi*100, color='orange', linestyle=':')
    ax3.axvline(yld_wf*100, color='green', linestyle='-',
                label=f'Yield={yld_wf:.1%}')
    ax3.set_title("Bootstrap yield\n(walk-forward OOS)")
    ax3.set_xlabel("Yield (%)"); ax3.legend(fontsize=7)

# ── AUC par année (walk-forward) ──────────────────────────────────────
ax4 = fig.add_subplot(gs[1, 1])
if len(df_wfsum) > 0:
    ax4.plot(df_wfsum['year'].astype(str), df_wfsum['auc'],
             marker='o', color='steelblue', linewidth=2)
    ax4.axhline(0.65, color='green', linestyle='--', alpha=0.7, label='Seuil 0.65')
    ax4.axhline(0.70, color='darkgreen', linestyle='--', alpha=0.7, label='Seuil 0.70')
    ax4.set_title("AUC par année\n(walk-forward OOS)")
    ax4.set_xlabel("Année"); ax4.set_ylabel("AUC")
    ax4.set_ylim(0.60, 0.80); ax4.legend(fontsize=8); ax4.grid(True)

# ── Saisonnalité OOS ──────────────────────────────────────────────────
ax5 = fig.add_subplot(gs[1, 2])
if len(df_wf) > 0:
    colors_s = ['green' if v>0 else 'red' for v in seas_wf['yield'].values]
    ax5.bar(seas_wf.index, seas_wf['yield'].values*100,
            color=colors_s, edgecolor='white')
    for i, (idx, row_s) in enumerate(seas_wf.iterrows()):
        ax5.text(i, row_s['yield']*100+(0.3 if row_s['yield']>=0 else -1.5),
                 f"n={int(row_s['n'])}", ha='center', va='bottom', fontsize=8)
    ax5.axhline(0, color='gray', linestyle='--')
    ax5.set_title("Saisonnalité — walk-forward OOS")
    ax5.set_ylabel("Yield (%)"); ax5.tick_params(axis='x', rotation=20)
    ax5.grid(axis='y', alpha=0.4)

# ── Bankrolls test set (2025+) ────────────────────────────────────────
ax6 = fig.add_subplot(gs[2, :2])
for lbl, df_r in sims.items():
    if len(df_r)>0:
        ax6.plot(df_r['bankroll'].values, label=lbl, alpha=0.85)
ax6.axhline(CFG['bankroll_init'], color='gray', linestyle='--', alpha=0.6)
ax6.set_title("Bankroll — test set (2025+)")
ax6.set_xlabel("Paris"); ax6.set_ylabel("Bankroll (€)")
ax6.legend(fontsize=8); ax6.grid(True)
ax6.yaxis.set_major_formatter(mtick.FormatStrFormatter('%.0f€'))

# ── Feature importances ───────────────────────────────────────────────
ax7 = fig.add_subplot(gs[2, 2])
fi_top = fi.head(10)
ax7.barh(fi_top['Feature'][::-1], fi_top['Importance'][::-1],
         color='steelblue', edgecolor='white')
ax7.set_title("Feature importances\n(modèle final)")
ax7.set_xlabel("Importance"); ax7.grid(axis='x', alpha=0.4)

plt.suptitle("Tennis Betting — Walk-Forward Validation complète",
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig("walkforward_results.png", dpi=150, bbox_inches='tight')
plt.show()
print("  Graphique sauvegardé : walkforward_results.png")

# ══════════════════════════════════════════════════════════════════════
# 7. RÉSUMÉ DÉCISIONNEL FINAL
# ══════════════════════════════════════════════════════════════════════
print("\n" + "="*65)
print("  RÉSUMÉ DÉCISIONNEL FINAL")
print("="*65)
print(f"\n  Stratégie : cote {CFG['cote_min']}–{CFG['cote_max']}"
      f" + {CFG['series_ok']}"
      f" + edge ≥ {CFG['min_edge']}")
print()
print(f"  ── Walk-Forward (hors-sample réel {wf_years[0]}–{wf_years[-1]}) ──")
if len(df_wf) > 0:
    print(f"  Paris OOS total   : {n_wf}  (~{n_wf//(wf_years[-1]-wf_years[0]+1)}/an)")
    print(f"  Win rate OOS      : {wr_wf:.2%}  (écart cal : {ec_wf:.2%})")
    print(f"  Yield OOS         : {yld_wf:+.2%}")
    print(f"  IC 95% bootstrap  : [{ci_lo:+.2%} ; {ci_hi:+.2%}]")
    print(f"  p-value           : {pval:.3f}")
    print(f"  Sharpe OOS        : {sh_wf:.2f}")
    print(f"  Années positives  : {n_pos}/{n_tot}")
    print()
    print(f"  ── Test set récent (2025+) ──")
    if len(df_best)>0:
        n_te=len(df_best); wr_te=df_best['won'].mean()
        yld_te=df_best['gain'].sum()/df_best['stake'].sum()
        sh_te=(df_best['gain'].mean()/df_best['gain'].std()*np.sqrt(n_te)
               if df_best['gain'].std()>0 else 0)
        print(f"  Paris             : {n_te}")
        print(f"  Win rate          : {wr_te:.2%}")
        print(f"  Yield             : {yld_te:+.2%}")
        print(f"  Sharpe            : {sh_te:.2f}")
    print()
    print(f"  ── Verdict ──")
    if ci_lo > 0 and pval < 0.05 and sh_wf > 1.0:
        print("  EDGE CONFIRME ✓")
        print("  IC entièrement positif + Sharpe > 1 + significatif à 5%")
        print("  => Stratégie exploitable. Commencer avec mises réduites")
        print("     (ex: 10% du Kelly calculé) et augmenter progressivement.")
    elif ci_lo > 0 and pval < 0.10:
        print("  EDGE PROBABLE ~")
        print("  IC positif mais Sharpe ou significativité limite.")
        print("  => Continuer à collecter. Ne pas miser en conditions réelles.")
    elif yld_wf > 0 and pval < 0.10:
        print("  SIGNAL PRESENT mais IC traverse zéro.")
        print("  => 200+ paris supplémentaires nécessaires pour confirmer.")
    else:
        print("  EDGE NON CONFIRME ✗")
        print("  => Ne pas miser. Revoir les features ou la stratégie.")
    print()
    if 'Q4 Oct-Dec' in seas_wf.index and seas_wf.loc['Q4 Oct-Dec','yield'] < 0:
        print("  Note saisonnière : Q4 (Oct–Déc) négatif → envisager de pauser")

# ══════════════════════════════════════════════════════════════════════
# 8. SAUVEGARDE
# ══════════════════════════════════════════════════════════════════════
joblib.dump(model,              f"model_final-{seed}.pkl")
joblib.dump(platt,              f"calibrateur_platt-{seed}.pkl")
joblib.dump(player_stats_final,  "players_stats.pkl")
joblib.dump(match_df,            "match_df.pkl")
joblib.dump(h2h,                 "h2h.pkl")
joblib.dump(h2h_surface,         "h2h_surface.pkl")
joblib.dump({
    'cfg': CFG, 'features': FEATURES,
    'wf_yield': yld_wf if len(df_wf)>0 else None,
    'wf_ci': (ci_lo, ci_hi) if len(df_wf)>0 else None,
    'wf_pval': pval if len(df_wf)>0 else None,
    'wf_sharpe': sh_wf if len(df_wf)>0 else None,
    'wf_n_bets': n_wf if len(df_wf)>0 else 0,
}, "config_betting.pkl")

print("\n  Artefacts sauvegardés :")
print(f"    model_final-{seed}.pkl  |  calibrateur_platt-{seed}.pkl")
print(f"    players_stats.pkl  |  match_df.pkl  |  h2h.pkl  |  h2h_surface.pkl")
print(f"    config_betting.pkl  |  walkforward_results.png")