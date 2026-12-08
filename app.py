import pandas as pd
import plotly.express as px
import streamlit as st

from etl import (
    convertir_numericos,
    convertir_porcentajes,
    detectar_filas_vacias,
    eliminar_duplicados,
    eliminar_filas_vacias,
    estandarizar_nulos,
    leer_csv,
    limpiar_espacios_texto,
    reporte_duplicados,
    resumen_dataframe,
    validar_columnas,
)

st.set_page_config(
    page_title="Análisis de Religiones en el Mundo",
    page_icon="🌍",
    layout="wide",
)

ARCHIVO_DATOS = "religiones_mundo.csv"

COLUMNAS_TEXTO = ["Country", "Region", "Dominant_Group"]
COLUMNAS_NUMERICAS = ["Year", "Population_Millions"]
COLUMNAS_PORCENTUALES = [
    "Christianity_Pct",
    "Islam_Pct",
    "Judaism_Pct",
    "Buddhism_Pct",
    "Hinduism_Pct",
    "Other_Pct",
    "Unaffiliated_Pct",
]
COLUMNAS_OBLIGATORIAS = COLUMNAS_TEXTO + COLUMNAS_NUMERICAS + COLUMNAS_PORCENTUALES

NOMBRES_ESPANOL = {
    "Country": "País",
    "Region": "Región",
    "Year": "Año",
    "Christianity_Pct": "Cristianismo (%)",
    "Islam_Pct": "Islam (%)",
    "Judaism_Pct": "Judaísmo (%)",
    "Buddhism_Pct": "Budismo (%)",
    "Hinduism_Pct": "Hinduismo (%)",
    "Other_Pct": "Otras religiones (%)",
    "Unaffiliated_Pct": "No afiliados (%)",
    "Population_Millions": "Población total (millones)",
    "Dominant_Group": "Grupo mayoritario",
    "Poblacion_Afiliada": "Población afiliada (millones)",
    "Diversidad": "Diversidad religiosa (%)",
}

NOMBRES_CORTOS = {
    "Christianity_Pct": "Cristianismo",
    "Islam_Pct": "Islam",
    "Judaism_Pct": "Judaísmo",
    "Buddhism_Pct": "Budismo",
    "Hinduism_Pct": "Hinduismo",
    "Other_Pct": "Otras religiones",
    "Unaffiliated_Pct": "No afiliados",
}

COLOR_BASE = "#2a78d6"
COLORES_RELIGION = {
    "Cristianismo": "#2a78d6",
    "Islam": "#1baf7a",
    "Hinduismo": "#eb6834",
    "Budismo": "#e6ab02",
    "Judaísmo": "#7570b3",
    "Otras religiones": "#a6761d",
    "No afiliados": "#666666",
}


@st.cache_data
def preparar_datos(ruta: str) -> tuple[pd.DataFrame, dict]:
    resumen_limpieza = {}

    df = leer_csv(ruta, sep=",", dtype=str)

    faltantes = validar_columnas(df, COLUMNAS_OBLIGATORIAS)
    if faltantes:
        st.error(f"Faltan columnas en el archivo: {', '.join(faltantes)}")
        st.stop()

    resumen_limpieza["filas_vacias"] = int(detectar_filas_vacias(df).sum())
    df = eliminar_filas_vacias(df)
    df = estandarizar_nulos(df)
    df = limpiar_espacios_texto(df)

    df = convertir_numericos(df, COLUMNAS_NUMERICAS, decimal=".", miles="")
    df = convertir_porcentajes(df, COLUMNAS_PORCENTUALES, decimal=".", miles="")

    resumen_limpieza["duplicados"] = reporte_duplicados(df)["cantidad_filas_duplicadas"] // 2
    df = eliminar_duplicados(df)

    df["Year"] = df["Year"].astype(int)

    # Cálculo de población con afiliación religiosa y porcentaje de minorías
    df["Poblacion_Afiliada"] = (
        df["Population_Millions"] * ((100 - df["Unaffiliated_Pct"]) / 100)
    ).round(2)
    df["Diversidad"] = (100 - df[COLUMNAS_PORCENTUALES].max(axis=1)).round(1)

    return df, resumen_limpieza


df, info_limpieza = preparar_datos(ARCHIVO_DATOS)

# Filtros laterales
st.sidebar.header("Filtros de búsqueda")

regiones = sorted(df["Region"].dropna().unique())
regiones_sel = st.sidebar.multiselect("Región", options=regiones, default=regiones)

anios = sorted(df["Year"].unique())
anios_sel = st.sidebar.multiselect("Año", options=anios, default=anios)

grupos = sorted(df["Dominant_Group"].dropna().unique())
grupos_sel = st.sidebar.multiselect("Grupo mayoritario", options=grupos, default=grupos)

datos = df.loc[
    df["Region"].isin(regiones_sel)
    & df["Year"].isin(anios_sel)
    & df["Dominant_Group"].isin(grupos_sel)
]

if datos.empty:
    st.warning("No hay datos disponibles para los filtros seleccionados.")
    st.stop()


def ajustar_grafico(fig, alto=430):
    fig.update_layout(
        height=alto,
        margin=dict(l=10, r=10, t=40, b=10),
        legend_title_text="",
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(128,128,128,0.15)")
    fig.update_yaxes(showgrid=False)
    return fig


st.title("🌍 Panorama Religioso Global (1950–2010)")
st.markdown(
    f"Análisis de la composición religiosa en **{df['Country'].nunique()} países** "
    f"distribuidos en **{df['Region'].nunique()} regiones**."
)

# 4 Métricas principales
m1, m2, m3, m4 = st.columns(4)
m1.metric("Países analizados", f"{datos['Country'].nunique()}")
m2.metric("Cristianismo promedio", f"{datos['Christianity_Pct'].mean():.1f}%")
m3.metric("Islam promedio", f"{datos['Islam_Pct'].mean():.1f}%")
m4.metric("No afiliados promedio", f"{datos['Unaffiliated_Pct'].mean():.1f}%")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "📊 Composición por región",
        "📈 Evolución temporal",
        "📦 Distribución y diversidad",
        "🔍 Comparativa por país",
        "📋 Datos limpios",
    ]
)

with tab1:
    st.subheader("Promedio de afiliación religiosa por región")
    por_region = datos.groupby("Region", as_index=False)[COLUMNAS_PORCENTUALES].mean().round(1)
    df_region = por_region.melt(
        id_vars="Region",
        value_vars=COLUMNAS_PORCENTUALES,
        var_name="Religion",
        value_name="Porcentaje",
    )
    df_region["Religion"] = df_region["Religion"].map(NOMBRES_CORTOS)

    fig1 = px.bar(
        df_region,
        x="Porcentaje",
        y="Region",
        color="Religion",
        orientation="h",
        labels={"Region": "Región", "Porcentaje": "Porcentaje promedio (%)"},
        color_discrete_map=COLORES_RELIGION,
    )
    fig1.update_layout(barmode="stack", legend=dict(orientation="h", y=1.12))
    fig1.update_xaxes(range=[0, 100], ticksuffix="%")
    st.plotly_chart(ajustar_grafico(fig1), width="stretch")

    st.subheader("Cantidad de registros según grupo mayoritario")
    conteo_grupos = (
        datos.groupby("Dominant_Group", as_index=False)
        .agg(Registros=("Country", "size"))
        .sort_values(by="Registros")
    )
    fig2 = px.bar(
        conteo_grupos,
        x="Registros",
        y="Dominant_Group",
        orientation="h",
        text_auto=True,
        labels={"Dominant_Group": "Grupo mayoritario", "Registros": "Cantidad de registros"},
        color_discrete_sequence=[COLOR_BASE],
    )
    st.plotly_chart(ajustar_grafico(fig2, alto=380), width="stretch")

with tab2:
    st.subheader("Evolución histórica entre 1950 y 2010")
    por_anio = (
        datos.groupby("Year", as_index=False)[COLUMNAS_PORCENTUALES]
        .mean()
        .round(1)
        .sort_values(by="Year")
    )
    df_anio = por_anio.melt(
        id_vars="Year",
        value_vars=COLUMNAS_PORCENTUALES,
        var_name="Religion",
        value_name="Porcentaje",
    )
    df_anio["Religion"] = df_anio["Religion"].map(NOMBRES_CORTOS)

    fig3 = px.line(
        df_anio,
        x="Year",
        y="Porcentaje",
        color="Religion",
        markers=True,
        labels={"Year": "Año", "Porcentaje": "Promedio (%)"},
        color_discrete_map=COLORES_RELIGION,
    )
    fig3.update_xaxes(dtick=30)
    fig3.update_yaxes(ticksuffix="%")
    fig3.update_layout(legend=dict(orientation="h", y=1.12))
    st.plotly_chart(ajustar_grafico(fig3), width="stretch")

    st.subheader("Relación entre población total y porcentaje de no afiliados")
    fig4 = px.scatter(
        datos,
        x="Population_Millions",
        y="Unaffiliated_Pct",
        hover_name="Country",
        hover_data={"Region": True, "Year": True},
        labels=NOMBRES_ESPANOL,
        color_discrete_sequence=[COLOR_BASE],
        opacity=0.75,
    )
    fig4.update_traces(marker=dict(size=9, line=dict(width=1, color="white")))
    fig4.update_yaxes(ticksuffix="%")
    st.plotly_chart(ajustar_grafico(fig4), width="stretch")

with tab3:
    st.subheader("Distribución del porcentaje de Cristianismo por región")
    fig5 = px.box(
        datos,
        x="Christianity_Pct",
        y="Region",
        points="all",
        hover_name="Country",
        hover_data={"Year": True},
        labels=NOMBRES_ESPANOL,
        color_discrete_sequence=[COLOR_BASE],
    )
    fig5.update_xaxes(ticksuffix="%")
    st.plotly_chart(ajustar_grafico(fig5), width="stretch")

    st.subheader("Frecuencia del índice de diversidad religiosa")
    fig6 = px.histogram(
        datos,
        x="Diversidad",
        nbins=15,
        labels=NOMBRES_ESPANOL,
        color_discrete_sequence=[COLOR_BASE],
    )
    fig6.update_traces(marker_line_width=1, marker_line_color="white")
    fig6.update_xaxes(ticksuffix="%")
    fig6.update_yaxes(title="Cantidad de registros")
    st.plotly_chart(ajustar_grafico(fig6, alto=380), width="stretch")

with tab4:
    st.subheader("Evolución religiosa por país")
    pais_sel = st.selectbox("Selecciona un país", sorted(datos["Country"].unique()))
    datos_pais = datos[datos["Country"] == pais_sel].sort_values(by="Year")

    df_pais = datos_pais.melt(
        id_vars="Year",
        value_vars=COLUMNAS_PORCENTUALES,
        var_name="Religion",
        value_name="Porcentaje",
    )
    df_pais["Religion"] = df_pais["Religion"].map(NOMBRES_CORTOS)

    fig7 = px.bar(
        df_pais,
        x="Year",
        y="Porcentaje",
        color="Religion",
        barmode="group",
        text_auto=True,
        labels={"Year": "Año", "Porcentaje": "Porcentaje (%)"},
        color_discrete_map=COLORES_RELIGION,
    )
    fig7.update_xaxes(type="category")
    fig7.update_yaxes(ticksuffix="%")
    fig7.update_layout(legend=dict(orientation="h", y=1.12))
    st.plotly_chart(ajustar_grafico(fig7), width="stretch")

with tab5:
    st.subheader("Dataset procesado")
    columnas_vista = COLUMNAS_OBLIGATORIAS + ["Poblacion_Afiliada", "Diversidad"]
    tabla_final = datos[columnas_vista].rename(columns=NOMBRES_ESPANOL)
    st.dataframe(tabla_final, width="stretch", hide_index=True)

    st.download_button(
        "Descargar datos en CSV",
        data=tabla_final.to_csv(index=False).encode("utf-8-sig"),
        file_name="religiones_filtrado.csv",
        mime="text/csv",
    )

    with st.expander("Resumen del proceso de limpieza (ETL)"):
        st.markdown(f"""
- **Filas vacías eliminadas:** {info_limpieza["filas_vacias"]}
- **Registros duplicados eliminados:** {info_limpieza["duplicados"]}
- **Conversión de porcentajes:** transformación de texto con `%` a valores numéricos decimales.
- **Variables calculadas:** `Poblacion_Afiliada` y `Diversidad`.
        """)
        st.dataframe(
            resumen_dataframe(df[columnas_vista].rename(columns=NOMBRES_ESPANOL)),
            width="stretch",
        )