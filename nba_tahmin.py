import pandas as pd
import numpy as np
import os
from xgboost import XGBClassifier
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
from imblearn.over_sampling import SMOTE
import warnings

warnings.filterwarnings('ignore')

# ---------------------------------------------------------
# AYARLAR
# ---------------------------------------------------------
DATA_PATH = 'data/'

team_map = {
    'ATL': 'Atlanta Hawks', 'BOS': 'Boston Celtics', 'BKN': 'Brooklyn Nets',
    'CHA': 'Charlotte Hornets', 'CHI': 'Chicago Bulls', 'CLE': 'Cleveland Cavaliers',
    'DAL': 'Dallas Mavericks', 'DEN': 'Denver Nuggets', 'DET': 'Detroit Pistons',
    'GSW': 'Golden State Warriors', 'HOU': 'Houston Rockets', 'IND': 'Indiana Pacers',
    'LAC': 'LA Clippers', 'LAL': 'Los Angeles Lakers', 'MEM': 'Memphis Grizzlies',
    'MIA': 'Miami Heat', 'MIL': 'Milwaukee Bucks', 'MIN': 'Minnesota Timberwolves',
    'NOP': 'New Orleans Pelicans', 'NYK': 'New York Knicks', 'OKC': 'Oklahoma City Thunder',
    'ORL': 'Orlando Magic', 'PHI': 'Philadelphia 76ers', 'PHX': 'Phoenix Suns',
    'POR': 'Portland Trail Blazers', 'SAC': 'Sacramento Kings', 'SAS': 'San Antonio Spurs',
    'TOR': 'Toronto Raptors', 'UTA': 'Utah Jazz', 'WAS': 'Washington Wizards'
}

# ---------------------------------------------------------
# 1. GELİŞMİŞ VERİ YÜKLEME (TÜM İSTATİSTİKLER)
# ---------------------------------------------------------
def load_and_engineer_features():
    print("⏳ İstatistikler yükleniyor (Gelişmiş Metrikler)...")
    
    feature_files = {
        'first-quarter.csv': 'Q1',
        'second-quarter.csv': 'Q2',
        'third-quarter.csv': 'Q3',
        'fourth-quarter.csv': 'Q4',
        'First-Half.csv': 'H1',
        'Second-Half.csv': 'H2',
        'Game-Segment.csv': 'Gen',
        'StarterBench-Starters.csv': 'Start',
        'StarterBench-Bench.csv': 'Bench'
    }
    
    try:
        base_df = pd.read_csv(os.path.join(DATA_PATH, 'first-quarter.csv'))
    except FileNotFoundError:
        print("HATA: CSV dosyaları bulunamadı.")
        exit()

    team_stats = pd.DataFrame(base_df['Team'].unique(), columns=['Team_Full'])
    
    for fname, prefix in feature_files.items():
        path = os.path.join(DATA_PATH, fname)
        if os.path.exists(path):
            df = pd.read_csv(path)
            
            # İstenen EKSTRA Sütunlar Eklendi (OREB, DREB, STL, BLK, FT% vb.)
            cols_to_use = [
                'Team', 'PTS', 'WIN%', 'FG%', '3P%', 'FT%', 
                'OREB', 'DREB', 'REB', 'AST', 'TOV', 'STL', 'BLK', '+/-',
                'FGA', '3PA', 'FTA'
            ]
            
            # Sadece dosyada mevcut olanları al
            cols = [c for c in cols_to_use if c in df.columns]
            
            temp = df[cols].copy()
            temp.columns = ['Team_Full'] + [f"{prefix}_{c}" for c in cols if c != 'Team']
            team_stats = pd.merge(team_stats, temp, on='Team_Full', how='left')
    
    # Eksikleri Doldur
    numeric_cols = team_stats.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 0:
        imputer = SimpleImputer(strategy='mean')
        team_stats[numeric_cols] = imputer.fit_transform(team_stats[numeric_cols])
    
    return team_stats

# ---------------------------------------------------------
# 2. HİKAYE VE FARK ANALİZİ (GELİŞMİŞ)
# ---------------------------------------------------------
def calculate_advanced_matchup(home_team, away_team, stats_db):
    h_s = stats_db[stats_db['Team_Full'] == home_team]
    a_s = stats_db[stats_db['Team_Full'] == away_team]
    
    # Veri Yoksa Sıfır Dön
    if h_s.empty or a_s.empty:
        cols = [c for c in stats_db.columns if c != 'Team_Full']
        return {f"Diff_{c}": 0 for c in cols}
    
    diff_data = {}
    
    # 1. TEMEL FARKLAR (Diff_PTS, Diff_REB vb.)
    feature_cols = [c for c in stats_db.columns if c != 'Team_Full']
    for col in feature_cols:
        h_val = h_s[col].values[0]
        a_val = a_s[col].values[0]
        diff_data[f"Diff_{col}"] = h_val - a_val

    # 2. ORANLAR (RATIOS) - Hücum Verimliliği
    # AST/TOV Oranı: Asist başına kaç top kaybı yapılıyor? (Yüksek iyidir)
    h_ast_tov = h_s.get('Gen_AST', 1).values[0] / max(h_s.get('Gen_TOV', 1).values[0], 1)
    a_ast_tov = a_s.get('Gen_AST', 1).values[0] / max(a_s.get('Gen_TOV', 1).values[0], 1)
    diff_data['Story_AST_TOV_Ratio'] = h_ast_tov - a_ast_tov

    # 3. RİBAUND HAKİMİYETİ (OREB & DREB)
    # Hücum ribaundu farkı = İkinci şans sayıları
    diff_data['Story_Paint_Dominance'] = (h_s.get('Gen_OREB', 0).values[0] - a_s.get('Gen_OREB', 0).values[0]) + \
                                         (h_s.get('Gen_DREB', 0).values[0] - a_s.get('Gen_DREB', 0).values[0])

    # 4. SAVUNMA DUVARI (STL + BLK)
    h_def = h_s.get('Gen_STL', 0).values[0] + h_s.get('Gen_BLK', 0).values[0]
    a_def = a_s.get('Gen_STL', 0).values[0] + a_s.get('Gen_BLK', 0).values[0]
    diff_data['Story_Defense_Intensity'] = h_def - a_def

    # 5. MAÇ SONU SOĞUKKANLILIK (FT%)
    diff_data['Story_Clutch_FT'] = h_s.get('Gen_FT%', 0).values[0] - a_s.get('Gen_FT%', 0).values[0]

    # 6. HİKAYE: MOMENTUM (Q1 + Q2 Farkı)
    h_start = h_s.get('Q1_PTS', 0).values[0] + h_s.get('Q2_PTS', 0).values[0]
    a_start = a_s.get('Q1_PTS', 0).values[0] + a_s.get('Q2_PTS', 0).values[0]
    diff_data['Story_FirstHalf_Momentum'] = h_start - a_start

    # 7. HİKAYE: DERİNLİK (Bench Farkı)
    diff_data['Story_Bench_Depth'] = h_s.get('Bench_PTS', 0).values[0] - a_s.get('Bench_PTS', 0).values[0]
    
    # 8. HİKAYE: GERİ DÖNÜŞ (Second Half Strength)
    diff_data['Story_SecondHalf_Killer'] = h_s.get('H2_PTS', 0).values[0] - a_s.get('H2_PTS', 0).values[0]

    return diff_data

def prepare_pipeline(stats_db):
    print("⏳ Maçlar işleniyor...")
    ft_df = pd.read_csv(os.path.join(DATA_PATH, 'Box-Scores.csv'))
    ht_df = pd.read_csv(os.path.join(DATA_PATH, 'First-Half-All.csv'))
    
    ft_df.columns = ft_df.columns.str.title()
    ht_df.columns = ht_df.columns.str.title()
    
    def create_id(row):
        if '@' in row['Match Up']: h, a = row['Match Up'].split(' @ ')[1], row['Team']
        elif ' vs. ' in row['Match Up']: h, a = row['Team'], row['Match Up'].split(' vs. ')[1]
        else: return None
        return f"{row['Game Date']}_{sorted([h, a])[0]}_{sorted([h, a])[1]}"

    ft_df['GID'] = ft_df.apply(create_id, axis=1)
    ht_df['GID'] = ht_df.apply(create_id, axis=1)
    ft_df['Team_Full'] = ft_df['Team'].map(team_map)
    
    ft_home = ft_df[ft_df['Match Up'].str.contains(' vs. ')][['GID', 'Team_Full']].rename(columns={'Team_Full':'Home'})
    ft_away = ft_df[ft_df['Match Up'].str.contains(' @ ')][['GID', 'Team_Full']].rename(columns={'Team_Full':'Away'})
    
    # Skorları ve Target'ı al
    games = pd.merge(ft_home, ft_away, on='GID')
    
    # Skor verilerini ekle
    ft_scores = ft_df[['GID', 'Team', 'Pts', 'Match Up']]
    # (Burada kod karmaşasını önlemek için basitleştirilmiş merge kullanıyorum)
    # FT Home/Away Score
    ft_h_s = ft_df[ft_df['Match Up'].str.contains(' vs. ')][['GID', 'Pts']].rename(columns={'Pts':'FT_H'})
    ft_a_s = ft_df[ft_df['Match Up'].str.contains(' @ ')][['GID', 'Pts']].rename(columns={'Pts':'FT_A'})
    
    ht_h_s = ht_df[ht_df['Match Up'].str.contains(' vs. ')][['GID', 'Pts']].rename(columns={'Pts':'HT_H'})
    ht_a_s = ht_df[ht_df['Match Up'].str.contains(' @ ')][['GID', 'Pts']].rename(columns={'Pts':'HT_A'})
    
    games = games.merge(ft_h_s, on='GID').merge(ft_a_s, on='GID').merge(ht_h_s, on='GID').merge(ht_a_s, on='GID')
    
    def get_target(row):
        res_ht = '1' if row['HT_H'] > row['HT_A'] else ('2' if row['HT_H'] < row['HT_A'] else 'X')
        res_ft = '1' if row['FT_H'] > row['FT_A'] else ('2' if row['FT_H'] < row['FT_A'] else 'X')
        if 'X' in res_ht or 'X' in res_ft: return None
        return f"{res_ht}/{res_ft}"
    
    games['Target'] = games.apply(get_target, axis=1)
    games.dropna(subset=['Target'], inplace=True)
    
    X_list = []
    y_list = []
    
    for _, row in games.iterrows():
        diffs = calculate_advanced_matchup(row['Home'], row['Away'], stats_db)
        X_list.append(diffs)
        y_list.append(row['Target'])
        
    X_df = pd.DataFrame(X_list)
    X_df.fillna(0, inplace=True)
    return X_df, pd.Series(y_list)

# ---------------------------------------------------------
# 3. ÇALIŞTIRMA VE TAHMİN
# ---------------------------------------------------------
if __name__ == "__main__":
    stats_db = load_and_engineer_features()
    X, y = prepare_pipeline(stats_db)
    
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    print(f"\n📊 Toplam Maç Verisi: {len(X)}")
    print(f"🧠 Model {len(X.columns)} adet Gelişmiş İstatistik (Advanced Stats) ile eğitiliyor...")
    
    # SMOTE
    try:
        smote = SMOTE(random_state=42, k_neighbors=3)
        X_resampled, y_resampled = smote.fit_resample(X, y_encoded)
        print("⚖️ Veri Dengeleme (SMOTE): Başarılı")
    except:
        X_resampled, y_resampled = X, y_encoded
        
    # XGBoost
    model = XGBClassifier(
        n_estimators=600,       # Daha güçlü
        learning_rate=0.01,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        n_jobs=-1,
        eval_metric='mlogloss'
    )
    
    scores = cross_val_score(model, X_resampled, y_resampled, cv=5, scoring='accuracy')
    print(f"✅ Doğruluk Skoru: %{scores.mean()*100:.1f}")
    
    model.fit(X_resampled, y_resampled)
    
    # Önemli Özellikleri Göster
    imps = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
    print("\n🏆 Modelin En Çok Dikkat Ettiği 3 Şey:")
    print(imps.head(3))
    
    while True:
        print("\n🏀 GELİŞMİŞ TAHMİN (Çıkış: 'q')")
        ev = input("Ev Sahibi (Örn: LAL): ").upper().strip()
        if ev == 'Q': break
        dep = input("Deplasman (Örn: BOS): ").upper().strip()
        if dep == 'Q': break
        
        if ev not in team_map or dep not in team_map:
            print("❌ Geçersiz Takım!")
            continue
            
        full_ev = team_map[ev]
        full_dep = team_map[dep]
        
        input_data = calculate_advanced_matchup(full_ev, full_dep, stats_db)
        df_input = pd.DataFrame([input_data]).reindex(columns=X.columns, fill_value=0)
        
        probs = model.predict_proba(df_input)[0]
        
        print(f"\n🔮 {ev} vs {dep} DETAYLI ANALİZ:")
        sorted_idx = np.argsort(probs)[::-1]
        
        for i in sorted_idx:
            cls = le.classes_[i]
            scr = probs[i] * 100
            bar = "█" * int(scr/5)
            
            note = ""
            if (cls == "1/2" or cls == "2/1") and scr > 20: note = "⚠️ SÜRPRİZ!"
            if scr > 65: note = "💎 BANKO"
            
            print(f"  {cls}: {bar} %{scr:.1f} {note}")
            
        # Hikaye Anlatımı
        h2_kill = input_data.get('Story_SecondHalf_Killer', 0)
        bench = input_data.get('Story_Bench_Depth', 0)
        ast_tov = input_data.get('Story_AST_TOV_Ratio', 0)
        defense = input_data.get('Story_Defense_Intensity', 0)
        
        print("\n📈 MAÇIN HİKAYESİ:")
        if abs(h2_kill) > 4:
            w = ev if h2_kill > 0 else dep
            print(f"- {w} ikinci yarılarda çok daha bitirici (+{abs(h2_kill):.1f} sayı).")
        if abs(bench) > 6:
            w = ev if bench > 0 else dep
            print(f"- {w} Bench katkısında büyük üstünlüğe sahip (+{abs(bench):.1f} sayı).")
        if abs(ast_tov) > 0.5:
            w = ev if ast_tov > 0 else dep
            print(f"- {w} hücumda topun kıymetini çok daha iyi biliyor (AST/TOV).")
        if abs(defense) > 2:
            w = ev if defense > 0 else dep
            print(f"- {w} savunmada (Blok+Top Çalma) rakibi boğabilir.")