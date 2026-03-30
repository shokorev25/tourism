import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

POI_PATH = 'files/poi_with_features.csv'
OUTPUT_IMAGE = 'files/correlation_matrix.png'

def main():
    if not os.path.exists(POI_PATH):
        print("Ошибка: файл не найден. Сначала запустите prepare_poi.py")
        return

    df = pd.read_csv(POI_PATH)

    feature_cols = ['poi_cafe', 'poi_hotel', 'poi_hostel', 'poi_recreation',
                    'poi_souvenir', 'poi_travel_agency', 'poi_attraction',
                    'nearest_locality_dist', 'nearest_road_dist', 'nearest_river_dist',
                    'lat', 'lon']
    avail = [c for c in feature_cols if c in df.columns]
    corr_df = df[avail].fillna(0)

    corr = corr_df.corr()

    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', square=True)
    plt.title('Корреляция признаков')
    plt.tight_layout()
    plt.savefig(OUTPUT_IMAGE, dpi=100)
    plt.close()
    print(f"Готово. Картинка сохранена: {OUTPUT_IMAGE}")

if __name__ == '__main__':
    main()