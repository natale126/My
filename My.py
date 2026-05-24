import streamlit as st
import numpy as np
import pandas as pd
from scipy.stats import norm
import plotly.graph_objects as go
import yfinance as yf
from datetime import datetime

# ==============================================================================
# 1. CORE MATEMATICO (Black-Scholes-Merton & Simulazione Statistica)
# ==============================================================================

def calcola_prezzo_bs(S, K, T, r, sigma, tipo="Call"):
    """Calcola il prezzo teorico di un'opzione. Se T <= 0, restituisce il valore intrinseco."""
    if T <= 0:
        return max(S - K, 0.0) if tipo == "Call" else max(K - S, 0.0)
    if sigma <= 0: 
        sigma = 0.001
        
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    
    if tipo == "Call":
        prezzo = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    else:
        prezzo = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
    return prezzo

def esegui_monte_carlo_pop(S_attuale, legs, giorni_target, r, n_sim=5000):
    """
    Calcola la Probabilità di Profitto (PoP) proiettando il prezzo del sottostante
    al giorno target e valutando il P&L complessivo della strategia multi-leg.
    """
    if giorni_target <= 0 or not legs:
        return 50.0  # Default di sicurezza
        
    t_sim = giorni_target / 365.0
    
    # Utilizziamo la volatilità media ponderata delle gambe come proxy della volatilità del titolo
    iv_media = np.mean([leg["IV"] for leg in legs])
    if iv_media <= 0: 
        iv_media = 0.30
        
    # Simulazione Geometrica del Moto Browniano per i prezzi alla data target
    z = np.random.normal(0, 1, n_sim)
    prezzi_simulati = S_attuale * np.exp((r - 0.5 * iv_media**2) * t_sim + iv_media * np.sqrt(t_sim) * z)
    
    profitti_simulati = np.zeros(n_sim)
    
    # Calcolo del P&L aggregato per ogni scenario simulato
    for leg in legs:
        moltiplicatore = leg["Quantità"]
        premio_pagato = leg["Premio Iniziale"]
        strike = leg["Strike"]
        tipo = leg["Tipo"]
        iv = leg["IV"]
        giorni_iniziali = leg["Giorni Totali"]
        
        giorni_residui = max(giorni_iniziali - giorni_target, 0)
        t_bs_residuo = giorni_residui / 365.0
        
        # Valore teorico di ogni opzione nello scenario simulato
        valori_futuri = np.array([calcola_prezzo_bs(S_sim, strike, t_bs_residuo, r, iv, tipo) for S_sim in prezzi_simulati])
        pnl_gamba = (valori_futuri - premio_pagato) * moltiplicatore * 100
        profitti_simulati += pnl_gamba
        
    # Percentuale dei trade finiti sopra lo zero (in profitto)
    pop = (np.sum(profitti_simulati > 0) / n_sim) * 100
    return pop

# ==============================================================================
# 2. SEZIONE INGESTIONE DATI DI MERCATO (Cached)
# ==============================================================================

@st.cache_data(ttl=600)
def scarica_anagrafica_titolo(ticker_sym):
    try:
        t = yf.Ticker(ticker_sym)
        storia = t.history(period="1d")
        if storia.empty:
            return None, None
        prezzo_att = storia['Close'].iloc[-1]
        scadenze = t.options
        return prezzo_att, scadenze
    except:
        return None, None

@st.cache_data(ttl=600)
def scarica_catena_opzioni(ticker_sym, scadenza_str):
    t = yf.Ticker(ticker_sym)
    opt = t.option_chain(scadenza_str)
    return opt.calls, opt.puts

# ==============================================================================
# 3. INTERFACCIA UTENTE (Streamlit Dashboard)
# ==============================================================================

st.set_page_config(page_title="OptionMatrix Pro", layout="wide")
st.title("🛡️ OptionMatrix Pro - Analizzatore Diagonale e Probabilistico")
st.write("Piattaforma di simulazione avanzata con calcolo del valore temporale esteso e matrici di posizionamento proxy.")

if 'legs' not in st.session_state:
    st.session_state.legs = []

# --- SIDEBAR: CONTROLLO STRATEGIA ---
st.sidebar.header("🔍 Sottostante e Mercato")
ticker_input = st.sidebar.text_input("Ticker USA (es. SPY, QQQ, NVDA)", value="SPY").upper()

prezzo_spot, elenco_scadenze = scarica_anagrafica_titolo(ticker_input)

if prezzo_spot and elenco_scadenze:
    st.sidebar.metric("Prezzo Spot Real-Time", f"{prezzo_spot:.2f} USD")
    st.sidebar.markdown("---")
    st.sidebar.header("🛠️ Configura Nuova Gamba")
    
    scadenza_sel = st.sidebar.selectbox("Data di Scadenza", elenco_scadenze)
    calls, puts = scarica_catena_opzioni(ticker_input, scadenza_sel)
    
    tipo_sel = st.sidebar.selectbox("Strumento", ["Call", "Put"])
    df_lavoro = calls if tipo_sel == "Call" else puts
    
    strikes_disponibili = sorted(df_lavoro['strike'].tolist())
    strike_sel = st.sidebar.selectbox("Seleziona Strike (K)", strikes_disponibili, index=len(strikes_disponibili)//2)
    
    # Estrazione dati reali dello strike
    dati_strike = df_lavoro[df_lavoro['strike'] == strike_sel].iloc[0]
    premio_mercato = dati_strike['lastPrice'] if dati_strike['lastPrice'] > 0 else dati_strike['midPrice'] if 'midPrice' in dati_strike else 1.0
    iv_mercato = dati_strike['impliedVolatility'] if dati_strike['impliedVolatility'] > 0 else 0.25
    
    st.sidebar.caption(f"Last Price: ${premio_mercato:.2f} | IV: {iv_mercato*100:.1f}%")
    
    direzione = st.sidebar.selectbox("Posizione", ["Acquista (Long)", "Vendi (Short)"])
    contratti = st.sidebar.number_input("Numero Contratti", min_value=1, value=1)
    
    if st.sidebar.button("➕ Inserisci in Matrice"):
        formato_data = "%Y-%m-%d"
        giorni_totali = (datetime.strptime(scadenza_sel, formato_data) - datetime.now()).days
        giorni_totali = max(giorni_totali, 1)
        
        nuova_leg = {
            "ID": f"Leg {len(st.session_state.legs) + 1}",
            "Scadenza": scadenza_sel,
            "Giorni Totali": giorni_totali,
            "Tipo": tipo_sel,
            "Strike": strike_sel,
            "Direzione": direzione,
            "Quantità": contratti if direzione == "Acquista (Long)" else -contratti,
            "Premio Iniziale": premio_mercato,
            "IV": iv_mercato
        }
        st.session_state.legs.append(nuova_leg)
        st.toast("Gamba registrata nella matrice!")
else:
    st.sidebar.error("Impossibile connettersi ai server o Ticker non valido.")

# --- CORPO CENTRALE: PORTAFOGLIO STRATEGICO ---
st.subheader("💼 Matrice Posizioni Aperte della Strategia")
if st.session_state.legs:
    df_visualizzazione = pd.DataFrame(st.session_state.legs)
    st.dataframe(df_visualizzazione[["ID", "Scadenza", "Giorni Totali", "Tipo", "Strike", "Direzione", "Quantità", "Premio Iniziale", "IV"]], use_container_width=True)
    if st.button("🗑️ Resetta e Svuota Strategia"):
        st.session_state.legs = []
        st.rerun()
else:
    st.info("Nessun contratto presente in portafoglio. Inserisci le opzioni usando la barra laterale.")

# --- SEZIONE CALCOLO PRO E CONFRONTO PROXY ---
if st.session_state.legs:
    st.markdown("---")
    
    # Parametri globali di simulazione
    tasso_risk_free = st.slider("Tasso di Interesse Interbancario (%)", 0.0, 10.0, 4.5) / 100
    giorni_max_portafoglio = max([l["Giorni Totali"] for l in st.session_state.legs])
    giorni_min_portafoglio = min([l["Giorni Totali"] for l in st.session_state.legs])
    
    st.subheader("⏳ Simulazione Evolutiva del Tempo")
    giorni_passati = st.slider("Sposta l'analisi in avanti (Giorni trascorsi da OGGI)", 0, int(giorni_max_portafoglio), 0)
    
    # 1. CALCOLO DELLA PROBABILITÀ DI PROFITTO (PoP)
    pop_calcolata = esegui_monte_carlo_pop(prezzo_spot, st.session_state.legs, giorni_passati, tasso_risk_free)
    
    # 2. CALCOLO DELLA MATRICE DI CONFRONTO PROXY (Teoria Trade Partner)
    st.subheader("📊 Matrice di Confronto Valore Temporale (Metodo Proxy)")
    st.write("Questo modulo estrae il valore 'indefinito' delle gambe lunghe confrontandole con un'opzione proxy azzerata nel tempo.")
    
    dati_proxy_tabella = []
    costo_totale_apertura = 0
    
    for l in st.session_state.legs:
        giorni_residui = max(l["Giorni Totali"] - giorni_passati, 0)
        t_bs_attuale = giorni_residui / 365.0
        
        # Valore teorico dinamico calcolato dal modello
        valore_teorico_dinamico = calcola_prezzo_bs(prezzo_spot, l["Strike"], t_bs_attuale, tasso_risk_free, l["IV"], l["Tipo"])
        # Valore proxy (scadenza immediata = solo valore intrinseco)
        valore_proxy_scaduto = calcola_prezzo_bs(prezzo_spot, l["Strike"], 0, tasso_risk_free, l["IV"], l["Tipo"])
        # Il valore temporale residuo è la differenza estrapolata dal modello
        valore_temporale_estratto = valore_teorico_dinamico - valore_proxy_scaduto
        
        costo_totale_apertura += l["Premio Iniziale"] * l["Quantità"] * 100
        
        dati_proxy_tabella.append({
            "Gamba": l["ID"],
            "Configurazione": f"{l['Tipo']} STK {l['Strike']}",
            "Scadenza Residua": f"{giorni_residui} Giorni",
            "Valore Teorico BS ($)": f"{valore_teorico_dinamico:.2f}",
            "Valore Proxy Scaduto ($)": f"{valore_proxy_scaduto:.2f}",
            "Valore Temporale Estratto ($)": f"{valore_temporale_estratto:.2f}"
        })
        
    st.table(pd.DataFrame(dati_proxy_tabella))
    
    # Visualizzazione delle metriche chiave
    col_m1, col_m2 = st.columns(2)
    with col_m1:
        tipo_segno = "Debito Netto (Pagato)" if costo_totale_apertura > 0 else "Credito Netto (Incassato)"
        st.metric(f"Costo Strutturale Strategia ({tipo_segno})", f"${abs(costo_totale_apertura):.2f}")
    with col_m2:
        st.metric("Probabilità Statistica di Profitto (PoP)", f"{pop_calcolata:.1f} %")
        
    # 3. GENERAZIONE ASSE DI PAYOFF DINAMICO
    prezzi_asse_x = np.linspace(prezzo_spot * 0.8, prezzo_spot * 1.2, 300)
    pnl_asse_y = np.zeros_like(prezzi_asse_x)
    
    for l in st.session_state.legs:
        for i, S_x in enumerate(prezzi_asse_x):
            giorni_residui = max(l["Giorni Totali"] - giorni_passati, 0)
            t_bs_curva = giorni_residui / 365.0
            v_teorico = calcola_prezzo_bs(S_x, l["Strike"], t_bs_curva, tasso_risk_free, l["IV"], l["Tipo"])
            pnl_asse_y[i] += (v_teorico - l["Premio Iniziale"]) * l["Quantità"] * 100

    # GRAFICA INTERATTIVA PLOTLY
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=prezzi_asse_x, y=pnl_asse_y, name="Profilo di Rischio", line=dict(color='#00ff88', width=3.5)))
    fig.add_hline(y=0, line_dash="dash", line_color="#ff4b4b", opacity=0.7)
    fig.add_vline(x=prezzo_spot, line_dash="dot", line_color="yellow", annotation_text="Prezzo Spot d'Inserimento", annotation_position="top left")
    
    # Evidenziazione grafica del giorno di scadenza della prima gamba (se applicabile)
    if giorni_passati == giorni_min_portafoglio:
        fig.update_layout(title_text=f"Analisi Payoff a Scadenza Gamba Corta (Giorno +{giorni_passati}) - Struttura Grafica Asimmetrica")
    else:
        fig.update_layout(title_text=f"Analisi Payoff Evolutiva (Giorno +{giorni_passati})")
        
    fig.update_layout(xaxis_title="Prezzo Sottostante ($)", yaxis_title="Margine di Profitto / Perdita ($)", template="plotly_dark", hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)
