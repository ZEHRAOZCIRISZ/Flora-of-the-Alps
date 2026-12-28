"""Flora of the Alps -- 3D plant catalogue (Streamlit).

    streamlit run app.py
"""
import os
import sys

import cv2
import numpy as np
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plants_data import PLANTS, by_plate
import catalog_lib as C
import narrate

st.set_page_config(page_title='Flora of the Alps – 3B Katalog', page_icon='🌼', layout='wide')

CSS = """
<style>
.block-container {padding-top: 1.4rem; max-width: 1400px;}
.card-title {font-style: italic; font-weight: 700; font-size: 1.02rem; line-height: 1.25; margin: .25rem 0 0 0;}
.card-sub {font-size: .82rem; opacity: .7; margin-bottom: .35rem;}
.chip {display:inline-block; padding: 1px 9px; margin: 0 4px 4px 0; border-radius: 999px;
       font-size: .74rem; border: 1px solid rgba(128,128,128,.45);}
.tagrow {margin-top: .1rem;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

META = {p['plate']: C.meta(p) for p in PLANTS}


# ------------------------------------------------------------------ caches
@st.cache_data(show_spinner=False)
def get_thumb(plate):
    return C.make_thumb(by_plate(plate))


# ------------------------------------------------------------------ nav
def goto(plate):
    st.session_state['plate'] = plate
    st.session_state['focus'] = 'overview'
    if plate:
        st.query_params['plate'] = str(plate)
    elif 'plate' in st.query_params:
        del st.query_params['plate']


if 'plate' not in st.session_state:
    q = st.query_params.get('plate')
    st.session_state['plate'] = int(q) if q and str(q).isdigit() and int(q) in META else None
if 'focus' not in st.session_state:
    st.session_state['focus'] = 'overview'


# ------------------------------------------------------------------ catalogue page
def page_catalog():
    st.title('🌼 Flora of the Alps – 3B Bitki Kataloğu')
    st.caption("A. W. Bennett, *The Flora of the Alps* (1897), cilt I – 58 renkli plate. "
               "Her bitki gerçek bir 3B model dosyasıdır (GLB/PLY/OBJ); kartlara tıklayıp "
               "modeli döndürebilir, organları vurgulayabilir ve indirebilirsiniz.")

    families = sorted({m['family'] for m in META.values()})
    with st.sidebar:
        st.header('Filtreler')
        q = st.text_input('Ara (Latince, ortak ad, plate no)', '')
        fam = st.multiselect('Familya', families)
        habit = st.multiselect('Büyüme biçimi', sorted({m['habit'] for m in META.values()}))
        color = st.multiselect('Çiçek rengi', list(C.COLOR_GROUPS) + ['Diğer'])
        form = st.multiselect('Çiçek şekli', sorted({m['form'] for m in META.values()}))
        hmin, hmax = st.slider('Boy (inç)', 0, int(max(m['height_in'] for m in META.values())) + 1,
                               (0, int(max(m['height_in'] for m in META.values())) + 1))
        sort = st.selectbox('Sırala', ['Plate no', 'Latince ad', 'Familya', 'Boy (kısa→uzun)'])
        cols_n = st.select_slider('Sütun sayısı', [2, 3, 4, 5], value=4)

    def ok(m):
        s = q.strip().lower()
        if s and s not in f"{m['latin']} {m['common']} {m['family']} {m['plate']}".lower():
            return False
        return ((not fam or m['family'] in fam) and (not habit or m['habit'] in habit) and
                (not color or m['color'] in color) and (not form or m['form'] in form) and
                hmin <= m['height_in'] <= hmax)

    items = [m for m in META.values() if ok(m)]
    key = {'Plate no': lambda m: m['plate'], 'Latince ad': lambda m: m['latin'],
           'Familya': lambda m: (m['family'], m['plate']), 'Boy (kısa→uzun)': lambda m: m['height_in']}[sort]
    items.sort(key=key)

    c1, c2, c3 = st.columns(3)
    c1.metric('Gösterilen bitki', f'{len(items)} / {len(META)}')
    c2.metric('Familya', len({m['family'] for m in items}))
    c3.metric('3B model (GLB/PLY/OBJ)', len(items))
    with st.expander('Familyalara göre dağılım'):
        import pandas as pd
        s = pd.Series([m['family'] for m in items]).value_counts()
        if len(s):
            st.bar_chart(s)

    if not items:
        st.info('Filtrelere uyan bitki yok.')
        return
    for i in range(0, len(items), cols_n):
        row = st.columns(cols_n)
        for col, m in zip(row, items[i:i + cols_n]):
            with col:
                with st.container(border=True):
                    st.image(get_thumb(m['plate']), use_container_width=True)
                    st.markdown(f"<div class='card-title'>{m['latin']}</div>"
                                f"<div class='card-sub'>Plate {m['plate']} · {m['family']}"
                                f"{' · ' + m['common'] if m['common'] else ''}</div>"
                                f"<div class='tagrow'><span class='chip'>{m['habit']}</span>"
                                f"<span class='chip'>{m['color']}</span>"
                                f"<span class='chip'>~{m['height_in']:g} in</span></div>",
                                unsafe_allow_html=True)
                    st.button('Aç →', key=f"open{m['plate']}", on_click=goto, args=(m['plate'],),
                              use_container_width=True)


# ------------------------------------------------------------------ 3D model figure
from geometry import PID, PARTS
from export_models import mesh_arrays, export_plant, SC


@st.cache_data(show_spinner=False)
def mesh_cached(plate, g):
    V, F, rgb, part = mesh_arrays(by_plate(plate), g)
    return V * SC, F, rgb, part


def hexcol(rgb):
    c = (np.clip(rgb, 0, 1) * 255).astype(int)
    return ['#%02x%02x%02x' % tuple(x) for x in c]


@st.cache_data(show_spinner=False, max_entries=128)
def make_figure(plate, focus, g, zoom_organ, dark):
    import plotly.graph_objects as go
    V, F, rgb, part = mesh_cached(plate, g)
    names = C.FOCUS_PARTS.get(focus)
    col = rgb.copy()
    ctr = None
    if names:
        ids = [PID[n] for n in names]
        isf = np.isin(part, ids)
        if isf.any():
            grey = col.mean(1, keepdims=True) * 0.5 + 0.12
            col = np.where(isf[:, None], np.clip(col * 1.15 + 0.05, 0, 1), col * 0.35 + grey * 0.65)
            ctr = V[F[isf]].reshape(-1, 3)
    bg = '#0f1c26' if dark else '#eef2f5'
    fig = go.Figure(go.Mesh3d(
        x=V[:, 0], y=V[:, 1], z=V[:, 2], i=F[:, 0], j=F[:, 1], k=F[:, 2],
        facecolor=hexcol(col), flatshading=True, showscale=False,
        lighting=dict(ambient=0.62, diffuse=0.85, specular=0.05, roughness=0.9, fresnel=0.1),
        lightposition=dict(x=-300, y=-500, z=800), hoverinfo='skip'))
    lo, hi = V.min(0), V.max(0)
    scene = dict(aspectmode='data', xaxis=dict(visible=False), yaxis=dict(visible=False),
                 zaxis=dict(visible=False), bgcolor=bg,
                 camera=dict(up=dict(x=0, y=0, z=1), eye=dict(x=1.3, y=-1.6, z=0.9)))
    if zoom_organ and ctr is not None:
        c0 = (ctr.min(0) + ctr.max(0)) / 2
        r = max(float((ctr.max(0) - ctr.min(0)).max()) * 0.75, 0.01)
        scene.update(aspectmode='cube',
                     xaxis=dict(visible=False, range=[c0[0] - r, c0[0] + r]),
                     yaxis=dict(visible=False, range=[c0[1] - r, c0[1] + r]),
                     zaxis=dict(visible=False, range=[c0[2] - r, c0[2] + r]))
    fig.update_layout(scene=scene, margin=dict(l=0, r=0, t=0, b=0), height=640,
                      paper_bgcolor=bg, uirevision=f'{plate}-{zoom_organ}')
    return fig


def mime(ext):
    return {'glb': 'model/gltf-binary', 'ply': 'application/octet-stream', 'obj': 'text/plain'}[ext]


# ------------------------------------------------------------------ detail page
def page_detail(plate):
    sp = by_plate(plate)
    m = META[plate]
    nav = st.columns([1, 6, 1, 1])
    nav[0].button('← Katalog', on_click=goto, args=(None,))
    plates = sorted(META)
    k = plates.index(plate)
    if k > 0:
        nav[2].button('‹ Önceki', on_click=goto, args=(plates[k - 1],))
    if k < len(plates) - 1:
        nav[3].button('Sonraki ›', on_click=goto, args=(plates[k + 1],))

    st.markdown(f"## *{sp['latin']}*" + (f" · {sp['common']}" if sp.get('common') else ''))
    st.caption(f"Plate {plate} · Familya: {sp['family']} · Büyüme: {m['habit']} · "
               f"Boy ≈ {sp['H']:g} inç · Çiçek: {m['form']}, {m['color']}")

    paths = export_plant(sp)
    focus_opts = list(dict.fromkeys(['overview'] + [s[0] for s in sp['segs']]))
    if st.session_state.get('focus') not in focus_opts:
        st.session_state['focus'] = 'overview'

    left, right = st.columns([1, 3])
    with left:
        st.subheader('3B model')
        focus = st.selectbox('Vurgulanan organ', focus_opts, key='focus',
                             format_func=lambda f: C.FOCUS_TR.get(f, f))
        zoom_organ = st.checkbox('Organa yakınlaş', False, disabled=focus in ('overview', 'habit'))
        g = st.slider('Büyüme', 0.1, 1.0, 1.0, 0.05)
        dark = st.checkbox('Koyu arka plan', True)
        st.caption('Fare ile döndürün, tekerlekle yakınlaştırın, sağ tuşla kaydırın.')
        V, F, _, _ = mesh_cached(plate, 1.0)
        st.markdown(f"**Üçgen:** {len(F):,}  \n**Boy:** {(V[:, 2].max() - V[:, 2].min()) * 100:.1f} cm")
        st.markdown('**Modeli indir**')
        for ext, lab in (('glb', 'GLB (Blender, web, AR)'), ('ply', 'PLY (MeshLab)'), ('obj', 'OBJ')):
            with open(paths[ext], 'rb') as f:
                st.download_button(lab, f, file_name=os.path.basename(paths[ext]), mime=mime(ext),
                                   key=f'dl{ext}{plate}', use_container_width=True)
    with right:
        st.plotly_chart(make_figure(plate, focus, round(g, 2), zoom_organ, dark),
                        use_container_width=True, config={'displaylogo': False})
        seg = next((s for s in sp['segs'] if s[0] == focus), None)
        if seg:
            st.info(f"**{seg[2] if len(seg) > 2 else focus.upper()}** — {seg[1]}")

    with st.expander('Kitaptan özellikler (İngilizce anlatım metni)', expanded=False):
        for i, s in enumerate(sp['segs']):
            c1, c2 = st.columns([5, 1])
            tag = s[2] if len(s) > 2 else s[0].upper()
            c1.markdown(f"**{i + 1}. {tag}**  \n{s[1]}")
            c2.button('3B’de göster', key=f'show{plate}_{i}',
                      on_click=lambda f=s[0]: st.session_state.update(focus=f))
        st.divider()
        eng = st.selectbox('Seslendirme motoru', ['auto', 'gtts', 'pyttsx3', 'edge', 'espeak'], key='tts_audio')
        wav = os.path.join(C.HERE, 'work', f'plate{plate:02d}', 'narration.wav')
        if st.button('Seslendir'):
            try:
                be = narrate.pick_backend(eng)
                with st.spinner(f'Ses üretiliyor ({be.name})…'):
                    narrate.build_track([s[1] for s in sp['segs']],
                                        os.path.join(C.HERE, 'work', f'plate{plate:02d}'), be)
                if be.name == 'none':
                    st.warning('Ses motoru bulunamadı: `sudo apt install espeak-ng` ve `pip install gTTS pyttsx3`.')
            except Exception as e:
                st.error(f'Ses üretilemedi: {e}')
        if os.path.exists(wav):
            st.audio(wav)


# ------------------------------------------------------------------ router
plate = st.session_state.get('plate')
if plate:
    page_detail(plate)
else:
    page_catalog()
