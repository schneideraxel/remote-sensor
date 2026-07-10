### Script for Demi-Lune & conflicts village survey pastureland rainfall and NDVI downloads
### AS 🐚🫧🪼🪸
### 05.04.2026 (Last update)

from remote_sensor import download


def main() -> None:
    
#    download(
#        source="chirps",
#        aoi_filename="pasturelands.geojson",
#        unit_id="villid",
#        years='2005:2025',
#        frequency="monthly",
#        resolution="best",
#        cache=True,
#    )

#    download(
#        source="sentinel2_ndvi",
#        aoi_filename="pasturelands.geojson",
#        unit_id="villid",
#        years='2016:2025',
#        frequency="monthly",
#        resolution="best",
#        cache=True,
#    )

    download(
    source="modis_ndvi",
    aoi_filename="pasturelands.geojson",
    unit_id="villid",
    years="2005:2015",
    frequency="monthly",
    resolution="best",
    cache=True,
    )


if __name__ == "__main__":
    main()
