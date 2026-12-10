// AlphaEarth Foundations (GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL) — exportação dos sítios do benchmark.
// Cole no Code Editor do GEE. Exige conta GEE. Saída: GeoTIFF 64 bandas (A00..A63), 10 m, por sítio/ano.
var sites = ee.FeatureCollection('users/SEU_USUARIO/bccgfm_sites'); // subir data/sites/*.geojson como asset
var years = [2019, 2020, 2021, 2022, 2023, 2024, 2025];
var emb = ee.ImageCollection('GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL');

years.forEach(function (y) {
  var img = emb.filterDate(y + '-01-01', (y + 1) + '-01-01').mosaic();
  sites.toList(1000).evaluate(function (list) {
    list.forEach(function (f) {
      var feat = ee.Feature(f);
      Export.image.toDrive({
        image: img.clip(feat.geometry()),
        description: 'aef_' + f.properties.site_id + '_' + y,
        folder: 'bccgfm_alphaearth',
        region: feat.geometry(),
        scale: 10,
        crs: f.properties.epsg ? 'EPSG:' + f.properties.epsg : 'EPSG:4326',
        maxPixels: 1e10
      });
    });
  });
});

// MapBiomas Fogo 5.1 (produto AVALIADO) para os mesmos sítios:
var mbMensal = ee.Image('projects/mapbiomas-public/assets/brazil/fire/collection5_1/mapbiomas_fire_collection51_monthly_burned_v1');
// MCD64A1 (produto AVALIADO):
var mcd = ee.ImageCollection('MODIS/061/MCD64A1').select('BurnDate');
