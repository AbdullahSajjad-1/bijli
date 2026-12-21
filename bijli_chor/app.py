"""Bijli Chor: the live demo in a browser (plan section 7). The terminal version is demo.py.

    .venv/bin/streamlit run app.py          (or, with Streamlit installed: streamlit run app.py)

Open a section directly with ?act=0..5, for example http://localhost:8501/?act=2 ; add &solve=1 to
show the answer at once (handy when rehearsing). Every number comes from scenarios.py, which uses
our own QR. Household usage is real (PRECON); the theft, losses, noise and segment meters are simulated.
"""
import random
import re

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from scenarios import DemoStreet, detect, calibrate_alarm, protect, perfect_crime
from linalg_core import lstsq, apply_qt
import grid_act

# Colours: categorical slots 1-3 of the validated reference palette (identity), one status colour
# (flagged / alarm, always paired with an icon and a label), text inks for all text.
BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
CRITICAL = '#dc3c3d'
INK, MUTED, GRID = '#191919', '#666666', '#e3e3e3'
ROLES = {'Honest house': BLUE, 'Thief': ORANGE, 'Copied neighbour': AQUA}
FLAG_PCT = 15
ACTS = ['The idea', 'Act 1 · Naive thief', 'Act 2 · Smart thief', 'Act 3 · Protected meters',
        'Perfect crime', 'Grid finale']

st.set_page_config(page_title='Bijli Chor', page_icon='⚡', layout='wide')


# ---------------------------------------------------------------------------------------------
# Cached work
# ---------------------------------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def get_street(seed, G):
    return DemoStreet(seed, G)


@st.cache_resource(show_spinner='Setting the alarm threshold on 60 separate honest streets...')
def get_alarm(seed, G, loss_err):
    return calibrate_alarm(seed, G, loss_err)


@st.cache_data(show_spinner=False)
def get_grid(bus_index, shift, meter, size):
    return grid_act.run(attack_bus=bus_index, attack_shift=shift, naive_meter=meter, naive_size=size)


# ---------------------------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------------------------

def solve_gate(key, params, label='Solve', presolve=False):
    """A button that reveals the answer, and hides it again when the set-up changes."""
    if st.session_state.get(key + '_params') != params:
        st.session_state[key] = presolve
        st.session_state[key + '_params'] = params
    if st.button(label, key=key + '_button', type='primary', icon=':material/calculate:'):
        st.session_state[key] = True
    return st.session_state[key]


def house_picker(label, S, default, key, exclude=()):
    options = [i for i in range(S.H) if i not in exclude]
    default = default if default in options else options[0]
    return st.selectbox(label, options, index=options.index(default), format_func=lambda i: S.names[i], key=key)


def flag_list(S, flagged):
    return ', '.join(S.names[i] for i in sorted(flagged)) or 'nobody'


def house_frame(S, values, roles, flagged, se=None):
    """One row per house: value (% above the street median), role, flagged, optional +-2 se."""
    df = pd.DataFrame({'house': S.names, 'value': np.round(values, 2),
                       'role': [roles.get(i, 'Honest house') for i in range(S.H)],
                       'flagged': [i in flagged for i in range(S.H)]})
    top = df['value'].clip(lower=0)
    if se is not None:
        df['lo'], df['hi'] = np.round(values - 2 * se, 2), np.round(values + 2 * se, 2)
        top = np.maximum(top, df['hi'])
    span = max(float(np.nanmax(np.abs(values))), FLAG_PCT)
    df['mark_y'] = top + 0.06 * span
    df['label_y'] = top + 0.16 * span
    df['label'] = [('thief' if r == 'Thief' else 'neighbour' if r == 'Copied neighbour' else '') for r in df['role']]
    return df.iloc[np.argsort([house_number(n) for n in S.names], kind='stable')]


def house_number(name):
    digits = re.sub(r'\D', '', name)
    return int(digits) if digits else 0


def house_chart(df, y_title, threshold=FLAG_PCT, threshold_label='flag line: 15% above the street median'):
    order = list(df['house'])
    x = alt.X('house:N', sort=order, title=None,
              axis=alt.Axis(labelAngle=-90, labelColor=MUTED, labelFontSize=10, ticks=False, domainColor=GRID))
    color = alt.Color('role:N', scale=alt.Scale(domain=list(ROLES), range=list(ROLES.values())),
                      legend=alt.Legend(title=None, orient='top', direction='horizontal', labelColor=INK))
    tips = [alt.Tooltip('house:N', title='House'), alt.Tooltip('role:N', title='Role'),
            alt.Tooltip('value:Q', title=y_title, format='+.1f'), alt.Tooltip('flagged:N', title='Flagged')]
    if 'lo' in df:
        tips += [alt.Tooltip('lo:Q', title='-2 standard errors', format='+.1f'),
                 alt.Tooltip('hi:Q', title='+2 standard errors', format='+.1f')]
    base = alt.Chart(df)
    layers = [base.mark_bar(cornerRadiusEnd=3, opacity=0.95).encode(
        x=x, y=alt.Y('value:Q', title=y_title,
                     axis=alt.Axis(gridColor=GRID, domain=False, ticks=False, labelColor=MUTED, titleColor=MUTED)),
        color=color, tooltip=tips)]
    if 'lo' in df:
        layers.append(base.mark_rule(color=MUTED, strokeWidth=1.2).encode(x=x, y='lo:Q', y2='hi:Q'))
    th = pd.DataFrame({'y': [threshold], 't': [threshold_label]})
    layers.append(alt.Chart(th).mark_rule(color=INK, strokeDash=[4, 3], strokeWidth=1).encode(y='y:Q'))
    layers.append(alt.Chart(th).mark_text(align='left', dx=4, dy=-7, color=MUTED, fontSize=11)
                  .encode(y='y:Q', x=alt.value(0), text='t:N'))
    flagged = df[df['flagged']]
    if len(flagged):
        layers.append(alt.Chart(flagged).mark_point(shape='triangle-down', filled=True, size=90, color=CRITICAL, opacity=1)
                      .encode(x=x, y='mark_y:Q', tooltip=tips))
    labelled = df[df['label'] != '']
    if len(labelled):
        layers.append(alt.Chart(labelled).mark_text(color=INK, fontSize=11, fontWeight='bold')
                      .encode(x=x, y='label_y:Q', text='label:N'))
    return alt.layer(*layers).properties(height=340).configure_view(stroke=None)


def show_house_chart(df, y_title, caption=':red[▼] flagged by the rule. Hover a bar for its numbers.', **kw):
    st.altair_chart(house_chart(df, y_title, **kw), width='stretch')
    st.caption(caption)
    with st.expander('Show the numbers'):
        cols = [c for c in ('house', 'role', 'value', 'lo', 'hi', 'flagged') if c in df]
        st.dataframe(df[cols].rename(columns={'value': y_title}), hide_index=True, width='stretch')


def verdict_box(S, flagged, thief, neighbour=None, extra=''):
    flagged = set(int(i) for i in flagged)
    caught = thief in flagged
    framed = neighbour is not None and neighbour in flagged
    others = flagged - {thief, neighbour}
    parts = [f'Thief {S.names[thief]} **{"caught" if caught else "not caught"}**.']
    if neighbour is not None:
        parts.append(f'Neighbour {S.names[neighbour]} **{"wrongly flagged" if framed else "cleared"}**.')
    if others:
        parts.append(f'Also flagged by chance: {flag_list(S, others)}.')
    text = ' '.join(parts) + (' ' + extra if extra else '')
    if caught and not framed:
        st.success(text, icon=':material/check_circle:')
    elif framed:
        st.error(text, icon=':material/gpp_bad:')
    else:
        st.warning(text, icon=':material/visibility_off:')


def pct_above_median(scores):
    return 100 * (scores / np.median(scores) - 1)


# ---------------------------------------------------------------------------------------------
# Sidebar: the street
# ---------------------------------------------------------------------------------------------

qp = st.query_params
if 'seed' not in st.session_state:
    st.session_state.seed = int(qp.get('seed', 2026))
presolve = qp.get('solve') == '1'

with st.sidebar:
    st.subheader('The street')
    st.button('Pick a random street', icon=':material/shuffle:', width='stretch',
              on_click=lambda: st.session_state.update(seed=random.randint(0, 99999)))
    seed = st.number_input('Street number', min_value=0, max_value=99999, step=1, key='seed',
                           help='Each number picks a different 30-day window of the real PRECON homes.')
    st.subheader('Protected meters (Act 3)')
    G = st.select_slider('Segment meters on the street', options=[2, 4, 8], value=8)
    loss_err = st.select_slider('Line loss computed to within', options=[0.10, 0.25], value=0.10,
                                format_func=lambda e: f'{e:.0%}')
    S = get_street(int(seed), G)
    st.divider()
    st.caption(f'**{S.H} real homes** from PRECON (LUMS), {S.start:%d %b} to {S.end:%d %b %Y}. '
               f'Theft, line loss, noise and segment meters are simulated, so the truth is always known.')

st.title('⚡ Bijli Chor')
st.markdown('**Finding electricity theft with least squares, and proving which thefts no meter check can see.**')
c1, c2, c3, c4 = st.columns(4)
c1.metric('Homes on the street', S.H)
c2.metric('Equations (one per half-hour)', f'{S.T:,}')
c3.metric('Unknowns', S.H + 1, help='One honesty score per house, plus the fixed-loss term.')
c4.metric('Solver', 'Own QR', help='Householder QR written from scratch (linalg_core.py); no library solver.')

act_default = ACTS[int(qp.get('act', 0))] if str(qp.get('act', '0')).isdigit() and int(qp.get('act', 0)) < len(ACTS) else ACTS[0]
act = st.segmented_control('Section', ACTS, default=act_default, required=True, key='act',
                           label_visibility='collapsed', width='stretch')
st.divider()
thief0 = S.default_thief


# ---------------------------------------------------------------------------------------------
# The idea
# ---------------------------------------------------------------------------------------------

if act == ACTS[0]:
    left, right = st.columns([3, 2], gap='large')
    with left:
        st.subheader('The transformer sees more than the meters report')
        st.markdown(f'One week on this street, with {S.names[thief0]}\'s meter slowed to show 60% of its use. '
                    'The gap between the lines is line loss plus theft. Subtraction says how much is missing, '
                    'but not who took it.')
        o = detect(S, 'scaled', thief0, strength=0.4, check_twins=False)
        week = slice(0, min(336, S.T))
        times = [S.start + (S.slots[i] - S.slots[0]) * pd.Timedelta(minutes=30) for i in range(week.stop)]
        df = pd.concat([
            pd.DataFrame({'time': times, 'kW': o.transformer[week], 'series': 'Transformer reading'}),
            pd.DataFrame({'time': times, 'kW': o.meters[week].sum(1), 'series': 'Sum of the house meters'})])
        nearest = alt.selection_point(nearest=True, on='pointerover', fields=['time'], empty=False)
        base = alt.Chart(df).encode(
            x=alt.X('time:T', title=None, axis=alt.Axis(format='%a %d %b', labelColor=MUTED, gridColor=GRID, domainColor=GRID)),
            y=alt.Y('kW:Q', title='Street load (kW)', axis=alt.Axis(labelColor=MUTED, titleColor=MUTED, gridColor=GRID, domain=False)),
            color=alt.Color('series:N', scale=alt.Scale(domain=['Transformer reading', 'Sum of the house meters'], range=[BLUE, AQUA]),
                            legend=alt.Legend(title=None, orient='top', labelColor=INK)))
        lines = base.mark_line(strokeWidth=2)
        catcher = alt.Chart(df).mark_rule(opacity=0).encode(x='time:T').add_params(nearest)
        rule = alt.Chart(df).mark_rule(color=MUTED, strokeWidth=1).encode(x='time:T').transform_filter(nearest)
        dots = base.mark_point(filled=True, size=60).encode(
            opacity=alt.condition(nearest, alt.value(1), alt.value(0)),
            tooltip=[alt.Tooltip('time:T', format='%a %d %b %H:%M'), 'series:N', alt.Tooltip('kW:Q', format='.1f')])
        st.altair_chart(alt.layer(lines, catcher, rule, dots).properties(height=240).configure_view(stroke=None),
                        width='stretch')
        gap = pd.DataFrame({'time': times, 'kW': o.transformer[week] - o.meters[week].sum(1)})
        stolen = float((o.true[week, thief0] - o.clean[week, thief0]).mean())
        st.markdown(f'**The missing energy** (transformer minus meters): {gap.kW.mean():.2f} kW on average this week, '
                    f'{100 * gap.kW.sum() / o.transformer[week].sum():.1f}% of what the transformer delivered. '
                    f'The simulation knows the split: about {gap.kW.mean() - stolen:.2f} kW of line loss and '
                    f'{stolen:.2f} kW stolen. The detector has to work it out.')
        gnear = alt.selection_point(nearest=True, on='pointerover', fields=['time'], empty=False)
        gbase = alt.Chart(gap).encode(
            x=alt.X('time:T', title=None, axis=alt.Axis(format='%a %d %b', labelColor=MUTED, gridColor=GRID, domainColor=GRID)),
            y=alt.Y('kW:Q', title='Missing (kW)', axis=alt.Axis(labelColor=MUTED, titleColor=MUTED, gridColor=GRID, domain=False)))
        st.altair_chart(alt.layer(
            gbase.mark_line(strokeWidth=2, color=BLUE),
            alt.Chart(gap).mark_rule(opacity=0).encode(x='time:T').add_params(gnear),
            alt.Chart(gap).mark_rule(color=MUTED, strokeWidth=1).encode(x='time:T').transform_filter(gnear),
            gbase.mark_point(filled=True, size=60, color=BLUE).encode(
                opacity=alt.condition(gnear, alt.value(1), alt.value(0)),
                tooltip=[alt.Tooltip('time:T', format='%a %d %b %H:%M'), alt.Tooltip('kW:Q', title='Missing kW', format='.2f')]),
        ).properties(height=150).configure_view(stroke=None), width='stretch')
        st.markdown('**Give every house an unknown multiplier.** Each half-hour becomes one equation:')
        st.latex(r't_{\text{half-hour}} = k_1 m_1 + k_2 m_2 + \dots + k_{%d} m_{%d} + c' % (S.H, S.H))
        st.markdown(f'A month gives **{S.T:,} equations** in **{S.H + 1} unknowns**: M k = t, solved by least squares. '
                    'An honest house scores about 1 (a little more, because of line loss). '
                    'A house that hides half its use scores about 2.')
    with right:
        st.subheader('The 3-house example, solved by our QR')
        M = np.array([[2., 1, 1], [1, 3, 2], [1, 1, 3]]); t = np.array([5., 8, 8])
        fit = lstsq(M, t)
        sign = np.sign(np.diag(fit.R)); R = sign[:, None] * fit.R; c = sign * apply_qt(fit.V, t)[:3]
        st.dataframe(pd.DataFrame({'Half-hour': [1, 2, 3], 'Meter A': M[:, 0], 'Meter B': M[:, 1],
                                   'Meter C': M[:, 2], 'Transformer': t}).astype(int), hide_index=True, width='stretch')
        st.markdown('The meters add up to 4, 6 and 5, but the transformer saw 5, 8 and 8. Unknown multipliers a, b, c:')
        st.latex(r'\begin{aligned} 2a + b + c &= 5 \\ a + 3b + 2c &= 8 \\ a + b + 3c &= 8 \end{aligned}')
        st.markdown('Householder reflections turn it into a triangular system (R k = Qᵀt):')
        st.latex(r'\begin{aligned} %.2fa + %.2fb + %.2fc &= %.2f \\ %.2fb + %.2fc &= %.2f \\ %.2fc &= %.2f \end{aligned}'
                 % (R[0, 0], R[0, 1], R[0, 2], c[0], R[1, 1], R[1, 2], c[1], R[2, 2], c[2]))
        st.markdown(f'Back substitution: **c = {fit.k[2]:.0f}, b = {fit.k[1]:.0f}, a = {fit.k[0]:.0f}**. '
                    'House C uses twice what it reports.')


# ---------------------------------------------------------------------------------------------
# Act 1: a naive thief
# ---------------------------------------------------------------------------------------------

elif act == ACTS[1]:
    left, right = st.columns([1, 3], gap='large')
    with left:
        st.subheader('Act 1: a naive thief')
        thief = house_picker('Who steals?', S, thief0, 'a1_thief')
        shown = st.slider('Their meter shows', 30, 95, 60, 5, format='%d%% of real use', key='a1_shown')
        twins = st.checkbox('Add twin houses', key='a1_twins',
                            help='Makes two other houses use electricity almost identically, to show the SVD warning: '
                                 'houses whose usage looks the same cannot be told apart.')
        others = sorted((i for i in range(S.H) if i != thief), key=S.mean_use, reverse=True)
        twin = (others[0], others[1]) if twins else None
        solved = solve_gate('a1', (seed, thief, shown, twins), presolve=presolve)
    with right:
        if not solved:
            st.info(f'The meter readings and the transformer readings for {S.T:,} half-hours are in. '
                    f'Press **Solve** to find the honesty scores.', icon=':material/hourglass_top:')
        else:
            o = detect(S, 'scaled', thief, strength=1 - shown / 100, twin=twin)
            med = np.median(o.fit.scores)
            df = house_frame(S, pct_above_median(o.fit.scores), {thief: 'Thief'}, set(o.fit.flagged.tolist()),
                             se=100 * o.fit.se / med)
            verdict_box(S, o.fit.flagged, thief)
            m1, m2, m3 = st.columns(3)
            m1.metric('Thief\'s score above the median', f'{df.value[thief]:+.0f}%',
                      help=f'Theory (concept 11) predicted {100 * o.rho[thief]:+.0f}%.')
            m2.metric('Misfit (residual size)', f'{100 * o.fit.misfit:.1f}%')
            m3.metric('Condition number', f'{o.fit.cond:,.0f}', help='From our own SVD (inverse iteration on R).')
            if o.fit.twins:
                a, b = o.fit.twins[:2]
                st.warning(f'SVD warning: {S.names[a]} and {S.names[b]} use electricity almost identically '
                           f'(smallest singular value {o.fit.s_min:.4f}). Their own scores are unreliable '
                           f'(± {100 * o.fit.se[a] / med:.0f}% and ± {100 * o.fit.se[b] / med:.0f}%); '
                           'only their combined score means anything.', icon=':material/content_copy:')
            show_house_chart(df, 'Score above the street median (%)')
    with st.expander('The linear algebra in this act'):
        st.markdown('- **Least squares (concept 3).** No k fits all equations exactly, so we pick the k that makes '
                    '‖Mk − t‖ smallest: the residual is then perpendicular to every column, Mᵀr = 0.\n'
                    '- **Householder QR (concept 4).** M = QR with Q orthogonal, so ‖Mk − t‖ = ‖Rk − Qᵀt‖ plus a part '
                    'no k can change. Solve Rk = Qᵀt by back substitution.\n'
                    '- **Confidence (concept 7).** Scores have covariance σ²(RᵀR)⁻¹; the error bars are ± 2 standard errors.\n'
                    '- **The flag rule.** k_i > 1.15 × median(k), and (k_i − median) / se_i > 3.\n'
                    '- **SVD (concept 6).** A tiny smallest singular value means some houses\' columns almost cancel: '
                    'their scores cannot be separated.')


# ---------------------------------------------------------------------------------------------
# Act 2: a smart thief
# ---------------------------------------------------------------------------------------------

elif act == ACTS[2]:
    left, right = st.columns([1, 3], gap='large')
    with left:
        st.subheader('Act 2: a smart thief')
        kind = st.radio('What does the thief do?', ['Hangs a steady kunda load', 'Hides a load shaped like a neighbour\'s'],
                        key='a2_kind')
        thief = house_picker('Who steals?', S, thief0, 'a2_thief')
        if kind.startswith('Hangs'):
            size = st.slider('Hook load, as a multiple of the thief\'s own average use', 0.25, 2.0, 1.0, 0.25, key='a2_size')
            st.caption(f'That is a steady {size * S.mean_use(thief):.2f} kW, day and night.')
            neighbour, theft, strength = None, 'constant', size
        else:
            neighbour = house_picker('Whose usage is copied?', S, S.neighbour_elsewhere(thief), 'a2_nb', exclude=(thief,))
            strength = st.slider('Share of the neighbour\'s usage copied', 0.2, 1.0, 0.5, 0.1, key='a2_share')
            theft = 'mimic'
        solved = solve_gate('a2', (seed, kind, thief, neighbour, strength), presolve=presolve)
    with right:
        o = detect(S, theft, thief, neighbour, strength, check_twins=False)
        roles = {thief: 'Thief'} | ({neighbour: 'Copied neighbour'} if neighbour is not None else {})
        st.markdown('**Before solving: what theory says each score can do.** The rise of score i is '
                    'Δk_i = q_iᵀh / ‖q_i‖², where h is the stolen energy and q_i is the part of house i\'s usage '
                    'that no other column explains (Frisch–Waugh–Lovell).')
        show_house_chart(house_frame(S, 100 * o.rho, roles, set()), 'Predicted rise (%)',
                         caption='Theory only: no data has been fitted yet. Hover a bar for its number.',
                         threshold_label='a rise above 15% would be flagged')
        if solved:
            st.markdown('**After solving.**')
            extra = ''
            if theft == 'constant':
                base = detect(S, 'none', thief, check_twins=False)
                extra = (f'The fixed-loss term rose by {o.fit.fixed_loss - base.fit.fixed_loss:.2f} kW, almost exactly the '
                         f'stolen {strength * S.mean_use(thief):.2f} kW: it was booked as line loss.')
            else:
                extra = 'Least squares cannot tell the two causes apart: both give the same vector.'
            verdict_box(S, o.fit.flagged, thief, neighbour, extra)
            med = np.median(o.fit.scores)
            show_house_chart(house_frame(S, pct_above_median(o.fit.scores), roles, set(o.fit.flagged.tolist()),
                                         se=100 * o.fit.se / med), 'Score above the street median (%)')
        else:
            st.info('Press **Solve** to see whether the detector agrees with the theory.', icon=':material/hourglass_top:')
    with st.expander('The linear algebra in this act'):
        st.markdown('- **Why a steady load is invisible (concept 12).** The hook adds c·**1** to t. The all-ones vector is '
                    'itself a column of M, so least squares moves only the fixed-loss term by c: '
                    'k_new = (MᵀM)⁻¹Mᵀ(t + c·**1**) = k + c·e. No score and no residual changes.\n'
                    '- **Why a copied load frames the neighbour.** h = α·m_j lies in house j\'s column, so it raises '
                    'k_j by α and nobody else\'s score.\n'
                    '- **No threshold can fix this.** Two causes that produce the same vector cannot be separated by any '
                    'estimator. Only a new, independent measurement adds the missing direction (Act 3).')


# ---------------------------------------------------------------------------------------------
# Act 3: protected meters
# ---------------------------------------------------------------------------------------------

elif act == ACTS[3]:
    left, right = st.columns([1, 3], gap='large')
    with left:
        st.subheader('Act 3: protected meters')
        kind = st.radio('The theft', ['Steady kunda load', 'Copied neighbour on another segment',
                                      'Copied neighbour on the same segment'], key='a3_kind')
        thief = house_picker('Who steals?', S, thief0, 'a3_thief')
        if kind.startswith('Steady'):
            theft, neighbour, strength = 'constant', None, 1.0
        elif 'another' in kind:
            theft, neighbour, strength = 'mimic', S.neighbour_elsewhere(thief), 0.5
        else:
            theft, neighbour, strength = 'mimic', S.neighbour_same_segment(thief), 0.5
        if neighbour is not None:
            st.caption(f'{S.names[thief]} copies half of {S.names[neighbour]}\'s usage '
                       f'(segment {S.seg_of[neighbour] + 1}; the thief is on segment {S.seg_of[thief] + 1}).')
        else:
            st.caption(f'A steady {S.mean_use(thief):.2f} kW hook on segment {S.seg_of[thief] + 1}.')
        st.caption(f'{G} protected segment meters; the utility computes line loss to within {loss_err:.0%} '
                   'from cable data. Change both in the sidebar.')
        solved = solve_gate('a3', (seed, G, loss_err, kind, thief), label='Switch on protected meters', presolve=presolve)
    with right:
        if not solved:
            st.info('Without protected meters, this theft is invisible (Act 2). Press **Switch on protected meters**.',
                    icon=':material/hourglass_top:')
        else:
            alarm = get_alarm(int(seed), G, loss_err)
            res = protect(S, theft, thief, neighbour, strength, loss_err, alarm)
            seg = S.seg_of[thief]
            flagged = set(res.flagged.tolist())
            found = seg in res.lit
            others_lit = [s for s in res.lit if s != seg]
            if theft == 'constant':
                text = (f'Steady thief **{"found" if found else "not found"}** on segment {seg + 1}: '
                        f'suspects narrowed to {len(S.groups[seg])} homes.'
                        + (f' Other segments lit: {len(others_lit)}.' if others_lit else ' No other segment lit.'))
                (st.success if found and not others_lit else st.warning)(text, icon=':material/search:')
            else:
                extra = (f'Alarm on the thief\'s segment {"rang" if found else "stayed silent"}.')
                if 'same' in kind:
                    extra += ' This is the honest limit: the copied load lies in a column of the same block, so no test can see it.'
                verdict_box(S, flagged, thief, neighbour, extra)
            sdf = pd.DataFrame({'segment': [f'Segment {s + 1}' for s in range(G)],
                                'share': np.round(100 * res.shares, 2),
                                'homes': [', '.join(S.names[i] for i in g) for g in S.groups],
                                'role': ['Thief' if thief in g else 'Honest house' for g in S.groups],
                                'alarm': [s in res.lit for s in range(G)]})
            span = max(float(sdf['share'].abs().max()), 1)
            sdf['mark_y'] = sdf['share'].clip(lower=0) + 0.07 * span
            x = alt.X('segment:N', sort=list(sdf['segment']), title=None,
                      axis=alt.Axis(labelAngle=0, labelColor=MUTED, ticks=False, domainColor=GRID))
            tips = ['segment:N', alt.Tooltip('share:Q', title='Energy no meter explains (%)', format='+.2f'), 'homes:N', 'alarm:N']
            bars = alt.Chart(sdf).mark_bar(cornerRadiusEnd=3, size=38).encode(
                x=x, y=alt.Y('share:Q', title='Unexplained energy (%)',
                             axis=alt.Axis(gridColor=GRID, domain=False, ticks=False, labelColor=MUTED, titleColor=MUTED)),
                color=alt.Color('role:N', scale=alt.Scale(domain=['Honest house', 'Thief'], range=[BLUE, ORANGE]),
                                legend=alt.Legend(title=None, orient='top', labelExpr="datum.label == 'Thief' ? 'Segment with the thief' : 'Other segments'")),
                tooltip=tips)
            th = pd.DataFrame({'y': [100 * alarm.threshold], 't': [f'alarm line: {100 * alarm.threshold:.2f}%']})
            layers = [bars, alt.Chart(th).mark_rule(color=INK, strokeDash=[4, 3]).encode(y='y:Q'),
                      alt.Chart(th).mark_text(align='left', dx=4, dy=-7, color=MUTED, fontSize=11).encode(y='y:Q', x=alt.value(0), text='t:N')]
            if sdf['alarm'].any():
                layers.append(alt.Chart(sdf[sdf['alarm']]).mark_point(shape='triangle-down', filled=True, size=110,
                                                                       color=CRITICAL, opacity=1).encode(x=x, y='mark_y:Q', tooltip=tips))
            st.markdown('**The alarm on each segment**: energy left over after computed line loss and every meter\'s score.')
            st.altair_chart(alt.layer(*layers).properties(height=260).configure_view(stroke=None), width='stretch')
            st.caption(':red[▼] alarm. The threshold was set on 60 separate honest streets, never on this one.')
            st.markdown('**Scores, each segment solved on its own** (block least squares).')
            roles = {thief: 'Thief'} | ({neighbour: 'Copied neighbour'} if neighbour is not None else {})
            show_house_chart(house_frame(S, pct_above_median(res.scores), roles, flagged), 'Score above the median (%)')
    with st.expander('The linear algebra in this act'):
        st.markdown('- **New rows (concept 13).** Segment meters see A·s, where A has one row per meter. With the transformer '
                    'alone rank(A) = 1: only the total is known. With G segment meters rank(A) = G: a theft can be placed '
                    'on a segment, never on a house inside it.\n'
                    '- **Block least squares (concept 15).** M becomes block diagonal, so each segment is solved on its own '
                    'with the same QR, and fewer houses compete for each theft.\n'
                    '- **Computed loss (concept 14).** The fit cannot tell fixed loss from a steady theft (both are the 1s '
                    'column), so line loss is removed using the law the utility computes, and what is left is tested.\n'
                    '- **The limit.** A copied neighbour on the same segment is still in the same column space: no test sees it.')


# ---------------------------------------------------------------------------------------------
# Perfect crime
# ---------------------------------------------------------------------------------------------

elif act == ACTS[4]:
    left, right = st.columns([1, 3], gap='large')
    with left:
        st.subheader('The perfect crime')
        thief = house_picker('Who steals?', S, thief0, 'pc_thief')
        neighbour = house_picker('Whose meter carries the stolen usage?', S, S.neighbour_elsewhere(thief), 'pc_nb', exclude=(thief,))
        share = st.slider('Share of the thief\'s usage moved', 0.1, 0.6, 0.4, 0.05, key='pc_share')
        solved = solve_gate('pc', (seed, thief, neighbour, share), presolve=presolve)
    with right:
        if not solved:
            st.info('The thief rewires so that part of their usage runs through the neighbour\'s meter. Every reading '
                    'still adds up. Press **Solve**.', icon=':material/hourglass_top:')
        else:
            o = perfect_crime(S, thief, neighbour, share)
            dev = np.abs(o.exact.k[:S.H] - 1).max()
            st.error(f'With exact data every score is 1 to within {dev:.0e}: nobody can be flagged. '
                     f'{S.names[neighbour]} pays for **{o.kwh:,.0f} kWh** of {S.names[thief]}\'s electricity in 30 days.',
                     icon=':material/gpp_bad:')
            med = np.median(o.fit.scores)
            st.markdown('**With real noise and line loss:**')
            show_house_chart(house_frame(S, pct_above_median(o.fit.scores), {thief: 'Thief', neighbour: 'Copied neighbour'},
                                         set(o.fit.flagged.tolist()), se=100 * o.fit.se / med),
                             'Score above the street median (%)')
    with st.expander('The linear algebra in this act'):
        st.markdown('If the tampered readings still add up, then M·**1** = t exactly (plus the loss terms), so k = **1** has zero '
                    'residual and is a least squares solution. M has full column rank, so it is the only one: every house '
                    'scores 1. The neighbour is the victim, and nothing in t can show it.')


# ---------------------------------------------------------------------------------------------
# Grid finale
# ---------------------------------------------------------------------------------------------

else:
    left, right = st.columns([1, 3], gap='large')
    bus0, branch0 = grid_act.load_case()
    labels = grid_act.meter_labels(bus0, branch0)
    with left:
        st.subheader('Grid finale')
        st.caption('The IEEE 14-bus test grid. The operator estimates the voltage angle at every bus from 34 meters by '
                   'weighted least squares, and raises an alarm when the residual is too big.')
        meter = st.selectbox('Naive attack: tamper with one meter', range(len(labels)), index=3,
                             format_func=lambda i: labels[i], key='g_meter')
        bus = st.selectbox('Stealthy attack: shift the estimated angle at bus', list(range(2, 15)), index=4, key='g_bus')
        shift = st.slider('by (radians)', 0.05, 0.5, 0.2, 0.05, key='g_shift')
    with right:
        g = get_grid(bus - 1, shift, meter, 0.5)
        k1, k2, k3 = st.columns(3)
        k1.metric('Clean readings', f"J = {g['J_clean']:.2f}", help='J = rᵀWr, the weighted size of the residual.')
        k2.metric('One meter tampered', f"J = {g['J_naive']:,.1f}")
        k3.metric(f"Stealthy attack on {g['meters_changed']} meters", f"J = {g['J_stealth']:.2f}")
        a, b, c = st.columns(3)
        (a.error if g['J_clean'] > g['threshold'] else a.success)(
            'ALARM' if g['J_clean'] > g['threshold'] else 'Below the threshold', icon=':material/check_circle:')
        (b.error if g['J_naive'] > g['threshold'] else b.success)(
            'ALARM' if g['J_naive'] > g['threshold'] else 'Below the threshold', icon=':material/notifications_active:')
        (c.error if g['J_stealth'] > g['threshold'] else c.warning)(
            'ALARM' if g['J_stealth'] > g['threshold'] else 'Silent: estimate moved, alarm unchanged',
            icon=':material/visibility_off:')
        st.caption(f"Alarm threshold {g['threshold']:.1f} (χ², 99%, {g['dof']} degrees of freedom). "
                   f"The stealthy attack moved the estimate by {g['state_shift']:.2f} rad and changed the residual by "
                   f"{g['residual_change']:.0e}. ‖(I − K)H‖ = {g['hat_check']:.0e}.")
        changed = [(labels[i], float(g['attack'][i])) for i in range(len(labels)) if abs(g['attack'][i]) > 1e-9]
        st.markdown(f'**The {len(changed)} meters the attacker changes** (a = Hc: only meters next to bus {bus}):')
        st.dataframe(pd.DataFrame(changed, columns=['Meter', 'Change (per unit)']).round(3), hide_index=True, width='stretch')
    with st.expander('The linear algebra in this act'):
        st.markdown('The fitted readings are Kz with the hat matrix K = H(HᵀWH)⁻¹HᵀW, and (I − K)H = 0. So for any c, '
                    'r(z + Hc) = r(z): an attack that lies in the column space of H moves the estimate and leaves the alarm '
                    'exactly where it was. It is the kunda proof again, at the scale of a national grid '
                    '(Liu, Ning and Reiter, ACM CCS 2009).')

st.divider()
st.caption('Bijli Chor · Linear Algebra project · household data: PRECON (LUMS) · grid data: IEEE 14-bus (MATPOWER) · '
           'all solves use our own Householder QR (linalg_core.py)')
