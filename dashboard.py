"""Presentation for the research workspace."""
from math import sin, cos
from base64 import b64encode
from functools import lru_cache


@lru_cache(maxsize=1)
def sculpture():
    # Contours of a synthetic face, projected in three-quarter view.
    from math import exp, sqrt
    curves = []
    for row in range(-93,94):
        y = row/94
        points = []
        for j in range(141):
            a = -2.4+j*.026
            r = sqrt(1-y*y)
            x = r*sin(a)*(1-.24*max(y,0))
            z = r*cos(a)
            def bump(cx,cy,w,h):
                return exp(-((abs(x)-cx)/w)**2-((y-cy)/h)**2)
            z += max(0,cos(a))*(.34*bump(0,.17,.13,.12)+.16*bump(0,0,.12,.27)
                -.13*bump(.37,-.08,.22,.095)+.08*bump(.38,-.21,.29,.09)
                +.09*bump(.44,.14,.26,.15)+.12*bump(0,.42,.26,.06)
                +.09*bump(0,.51,.23,.045)+.16*bump(0,.76,.34,.16))
            points.append(f"{203+147*(.68*x+.74*z):.1f},{198+185*y-12*x:.1f}")
        curves.append(f'<polyline points="{" ".join(points)}"/>')
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 430 400">'
           '<defs><linearGradient id="g"><stop stop-color="#272060"/><stop offset=".55" stop-color="#9873ff"/><stop offset="1" stop-color="#54deff"/></linearGradient></defs>'
           '<g fill="none" stroke="url(#g)" stroke-width=".85" stroke-opacity=".86" stroke-dasharray="1 1.6">'
           + ''.join(curves) + '</g></svg>')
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
    st.markdown(f'<section class="hero"><img alt="" src="data:image/svg+xml;base64,{sculpture()}"><small>PSYCHOLOGICAL STATE ANALYSIS</small><div role="heading" aria-level="1" class="headline">Language.<br>Voice.<br>Expression.</div><div class="intro">Compare signals across three AI models.<br>For research use only.</div><a href="#modules">Explore modules &darr;</a></section>', unsafe_allow_html=True)
    st.subheader("Analysis modules", anchor="modules")
    for col, (name, description, key, path) in zip(st.columns(3), modules):
        with col:
            status = "Result available" if st.session_state[key+"_result"] else "No result yet"
            st.markdown(f'<article class="module {key}"><div class="module-top"><svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" aria-hidden="true"><path d="{path}"/></svg><span>{status}</span></div><div role="heading" aria-level="3" class="module-name">{name} analysis</div><div>{description}</div></article>', unsafe_allow_html=True)
            st.button(f"Open {name.lower()} analysis →", key="btn_to_"+key,
                      use_container_width=True, on_click=navigate, args=(name+" Analysis",))
    st.divider()
    left, right = st.columns([2, 1])
    left.markdown(f"**Combined results**  ·  {count} of 3 modules have results")
    left.progress(count/3)
    right.button("View combined results →", type="primary", use_container_width=True,
                 on_click=navigate, args=("Multimodal Results",))
