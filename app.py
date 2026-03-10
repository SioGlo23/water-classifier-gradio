import gradio as gr
import tempfile
from pathlib import Path
import zipfile
import rasterio
from rasterio.features import geometry_mask, rasterize, shapes
from rasterio.windows import Window
import geopandas as gpd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from scipy.ndimage import label as ndi_label
from scipy.ndimage import sum_labels
from shapely.geometry import shape
import requests
from urllib.parse import urlparse

def process_water(raster_input, quarry_files, training_files, water_class, quarry_class, smoothing, min_size, label_field, use_url=False, url=""):
    try:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)

            # === Загрузка снимка ===
            if use_url and url:
                r = requests.get(url, stream=True, timeout=60)
                r.raise_for_status()
                raster_path = tmp / "input.tif"
                with open(raster_path, "wb") as f:
                    for chunk in r.iter_content(chunk_size=8192):
                        f.write(chunk)
            else:
                raster_path = tmp / "input.tif"
                with open(raster_path, "wb") as f:
                    f.write(raster_input.getbuffer())

            # === Сохранение шейпфайлов ===
            for f in quarry_files + training_files:
                (tmp / f.name).write_bytes(f.getbuffer())

            shp_files = list(tmp.glob("*.shp"))
            quarry_shp = shp_files[0]
            training_shp = shp_files[1]

            # === Основная обработка (точно как раньше, но по блокам) ===
            with rasterio.open(raster_path) as src:
                transform = src.transform
                height, width = src.height, src.width
                crs = src.crs
                nodata_val = src.nodata
                block_size = 512

            gdf_quarry = gpd.read_file(quarry_shp)
            gdf_train = gpd.read_file(training_shp)

            if label_field not in gdf_train.columns:
                return f"Ошибка: поле '{label_field}' не найдено. Доступные поля: {list(gdf_train.columns)}"

            if gdf_quarry.crs != crs: gdf_quarry = gdf_quarry.to_crs(crs)
            if gdf_train.crs != crs: gdf_train = gdf_train.to_crs(crs)
            gdf_train = gdf_train[gdf_train[label_field].notna()]

            inside_mask = ~geometry_mask(list(gdf_quarry.geometry), out_shape=(height, width),
                                         transform=transform, all_touched=True, invert=False)

            # Обучение
            train_shapes = [(geom, int(label)) for geom, label in zip(gdf_train.geometry, gdf_train[label_field])]
            label_raster = rasterize(train_shapes, out_shape=(height, width), transform=transform, fill=0, dtype=np.uint8)

            train_mask = (label_raster > 0) & inside_mask
            with rasterio.open(raster_path) as src:
                train_features = src.read(window=Window(0,0,width,height))[:, train_mask].T
            train_labels = label_raster[train_mask]

            clf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1, class_weight='balanced')
            clf.fit(train_features, train_labels)

            # Предсказание по блокам
            class_raster = np.zeros((height, width), dtype=np.uint8)
            with rasterio.open(raster_path) as src:
                for row in range(0, height, block_size):
                    h = min(block_size, height - row)
                    block = src.read(window=Window(0, row, width, h))
                    valid = inside_mask[row:row+h]
                    if nodata_val is not None:
                        valid = valid & ~np.any(block == nodata_val, axis=0)
                    if np.any(valid):
                        class_raster[row:row+h][valid] = clf.predict(block[:, valid].T)

            class_raster[class_raster == 3] = 1

            # Чистка и векторизация (как раньше)
            water_mask = (class_raster == 1) & inside_mask
            labeled, n = ndi_label(water_mask)
            if n > 0:
                sizes = sum_labels(water_mask.astype(int), labeled, index=np.arange(1, n+1))
                small = np.where(sizes < min_size)[0] + 1
                if len(small) > 0:
                    class_raster[np.isin(labeled, small)] = 2

            shape_gen = shapes((class_raster == 1).astype(np.uint8), mask=(class_raster == 1), transform=transform)
            geoms = [shape(geom) for geom, val in shape_gen if val == 1]
            water_gdf = gpd.GeoDataFrame(geometry=geoms, crs=crs) if geoms else gpd.GeoDataFrame(geometry=[], crs=crs)

            if len(water_gdf) > 0:
                water_gdf.geometry = water_gdf.geometry.buffer(smoothing).buffer(-smoothing).simplify(0.5)
                water_gdf = water_gdf[~water_gdf.geometry.is_empty]

            # Финальный вектор
            water_union = water_gdf.geometry.unary_union if len(water_gdf) > 0 else None
            final_gdf = gpd.GeoDataFrame(geometry=[], crs=crs)
            final_gdf['class'] = []
            for geom in gdf_quarry.geometry:
                diff = geom.difference(water_union) if water_union else geom
                if not diff.is_empty:
                    if diff.geom_type == 'Polygon':
                        final_gdf = gpd.GeoDataFrame(geometry=final_gdf.geometry.tolist() + [diff], crs=crs)
                        final_gdf['class'] = final_gdf['class'].tolist() + [quarry_class]
                    else:
                        for p in diff.geoms:
                            final_gdf = gpd.GeoDataFrame(geometry=final_gdf.geometry.tolist() + [p], crs=crs)
                            final_gdf['class'] = final_gdf['class'].tolist() + [quarry_class]
            for g in water_gdf.geometry:
                final_gdf = gpd.GeoDataFrame(geometry=final_gdf.geometry.tolist() + [g], crs=crs)
                final_gdf['class'] = final_gdf['class'].tolist() + [water_class]

            # Сохранение ZIP
            base = "result"
            result_shp = tmp / f"{base}_class.shp"
            final_gdf.to_file(result_shp)

            zip_path = tmp / f"{base}_class.zip"
            with zipfile.ZipFile(zip_path, 'w') as z:
                for ext in ['.shp','.shx','.dbf','.prj','.cpg']:
                    f = result_shp.with_suffix(ext)
                    if f.exists():
                        z.write(f, f.name)

            return zip_path

    except Exception as e:
        return f"Ошибка: {str(e)}"

# ====================== ИНТЕРФЕЙС ======================
with gr.Blocks(title="Классификация воды в карьере") as demo:
    gr.Markdown("# 🛰️ Классификация воды в карьере (Gradio)\nПоддержка снимков до 2+ ГБ")

    with gr.Tab("Загрузить файлы"):
        raster = gr.File(label="Снимок (.tif)", file_types=[".tif", ".tiff"])
        quarry = gr.File(label="Вектор карьера (все файлы .shp)", file_count="multiple")
        training = gr.File(label="Эталоны (все файлы .shp)", file_count="multiple")

    with gr.Tab("По ссылке (для больших снимков)"):
        url = gr.Textbox(label="Публичная ссылка на снимок (Яндекс.Диск / Google Drive)", placeholder="https://...")
        gr.Markdown("**Важно:** Сделай ссылку публичной (прямой скачивание).")

    water_class = gr.Number(label="Класс воды", value=9)
    quarry_class = gr.Number(label="Класс карьера", value=45)
    smoothing = gr.Number(label="Сглаживание (метры)", value=3.0)
    min_size = gr.Number(label="Мин. размер воды (пиксели)", value=30)
    label_field = gr.Textbox(label="Имя поля класса в эталонах", value="class")

    use_url = gr.Checkbox(label="Использовать режим по ссылке", value=False)

    output = gr.File(label="Результат (ZIP)")

    btn = gr.Button("🚀 Запустить классификацию", variant="primary")

    btn.click(
        process_water,
        inputs=[raster, quarry, training, water_class, quarry_class, smoothing, min_size, label_field, use_url, url],
        outputs=output
    )

demo.launch(
    server_name="0.0.0.0",
    server_port=7860,
    max_file_size="5gb",          # ← разрешаем до 5 ГБ
    share=True                    # создаёт публичную ссылку
)