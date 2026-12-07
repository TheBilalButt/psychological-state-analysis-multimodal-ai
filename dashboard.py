"""Presentation for the research workspace."""
from math import sin, cos, tau
from base64 import b64encode
from functools import lru_cache


@lru_cache(maxsize=1)
def sculpture():
    # Rotating elliptical contours form a twisted torus.
    rings = []
    for i in range(160):
        t = tau*i/160
        x, y = 210+114*cos(t), 160+83*sin(t)
        color = f"hsl({207+53*sin(t)},95%,{72+14*cos(3*t)}%)"
        rings.append(f'<ellipse cx="{x:.1f}" cy="{y:.1f}" rx="74" ry="32" transform="rotate({i*3.375} {x:.1f} {y:.1f})" stroke="{color}"/>')
    svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 420 320"><g fill="none" stroke-width="1.3">' + ''.join(rings) + '</g></svg>'
    return b64encode(svg.encode()).decode()


def overview(st):
    def navigate(page):
        st.session_state.page = page

    modules = [
        ("Text", "Review emotion scores and language patterns in a written passage.", "text", "M4 6h16M4 12h12M4 18h8"),
        ("Speech", "Explore vocal emotion, pitch and speaking rate in a recording.", "speech", "M3 10v4M7 6v12M12 2v20M17 7v10M21 10v4"),
        ("Facial", "Upload a portrait or use your camera to explore visible expressions.", "face", "M8 3H3v5M16 3h5v5M3 16v5h5M21 16v5h-5M9 10v1M15 10v1M9 15q3 3 6 0"),
    ]
    count = sum(bool(st.session_state[k+"_result"]) for _, _, k, _ in modules)
    st.markdown(f'<section class="hero"><img alt="" src="data:image/svg+xml;base64,{sculpture()}"><small>MULTIMODAL AI &nbsp; / &nbsp; RESEARCH</small><h1>Psychological state<br>analysis</h1><div>Explore language, voice and facial expression together.<br>Model estimates are for research only.</div></section>', unsafe_allow_html=True)
    st.subheader("Analysis modules")
    for col, (name, description, key, path) in zip(st.columns(3), modules):
        with col:
            status = "Result available" if st.session_state[key+"_result"] else "No result yet"
            st.markdown(f'<article class="module {key}"><svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" aria-hidden="true"><path d="{path}"/></svg><span>{status}</span><h3>{name} analysis</h3>{description}</article>', unsafe_allow_html=True)
            st.button(f"Open {name.lower()} analysis →", key="btn_to_"+key,
                      use_container_width=True, on_click=navigate, args=(name+" Analysis",))
    st.divider()
    left, right = st.columns([2, 1])
    left.markdown(f"**Combined results**  ·  {count} of 3 modules have results")
    left.progress(count/3)
    right.button("View combined results →", type="primary", use_container_width=True,
                 on_click=navigate, args=("Multimodal Results",))
