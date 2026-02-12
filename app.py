import streamlit as st
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import rasterio
import faiss
import os
import json
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import io
import time

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="SatHash — Satellite Image Retrieval",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

/* Remove default streamlit padding */
.block-container { padding-top: 1.5rem; padding-bottom: 1rem; max-width: 1400px; }

/* Hero header */
.hero-header {
    background: linear-gradient(135deg, #0a0e1a 0%, #0d1f3c 50%, #0a1628 100%);
    border: 1px solid rgba(56, 189, 248, 0.2);
    border-radius: 16px;
    padding: 2rem 2.5rem;
    margin-bottom: 1.5rem;
    position: relative;
    overflow: hidden;
}
.hero-header::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0; bottom: 0;
    background: radial-gradient(ellipse at 20% 50%, rgba(56, 189, 248, 0.06) 0%, transparent 60%),
                radial-gradient(ellipse at 80% 20%, rgba(99, 102, 241, 0.06) 0%, transparent 50%);
    pointer-events: none;
}
.hero-title {
    font-family: 'Space Mono', monospace;
    font-size: 2rem;
    font-weight: 700;
    color: #f0f9ff;
    letter-spacing: -0.5px;
    margin: 0 0 0.3rem 0;
}
.hero-title span { color: #38bdf8; }
.hero-sub {
    color: rgba(148, 163, 184, 0.9);
    font-size: 0.9rem;
    font-weight: 300;
    letter-spacing: 0.3px;
    margin: 0;
}
.hero-tags {
    display: flex;
    gap: 8px;
    margin-top: 1rem;
    flex-wrap: wrap;
}
.tag {
    background: rgba(56, 189, 248, 0.1);
    border: 1px solid rgba(56, 189, 248, 0.25);
    color: #7dd3fc;
    font-family: 'Space Mono', monospace;
    font-size: 0.65rem;
    padding: 3px 10px;
    border-radius: 20px;
    letter-spacing: 0.5px;
}

/* Metric cards */
.metric-row {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 12px;
    margin-bottom: 1.5rem;
}
.metric-card {
    background: #0f172a;
    border: 1px solid rgba(51, 65, 85, 0.8);
    border-radius: 12px;
    padding: 1rem 1.2rem;
    text-align: center;
    transition: border-color 0.2s;
}
.metric-card:hover { border-color: rgba(56, 189, 248, 0.4); }
.metric-val {
    font-family: 'Space Mono', monospace;
    font-size: 1.6rem;
    font-weight: 700;
    color: #38bdf8;
    line-height: 1;
    margin-bottom: 4px;
}
.metric-val.green { color: #4ade80; }
.metric-val.amber { color: #fbbf24; }
.metric-val.purple { color: #a78bfa; }
.metric-lbl {
    font-size: 0.7rem;
    color: #64748b;
    text-transform: uppercase;
    letter-spacing: 1px;
    font-weight: 500;
}

/* Section headings */
.section-head {
    font-family: 'Space Mono', monospace;
    font-size: 0.75rem;
    color: #38bdf8;
    letter-spacing: 2px;
    text-transform: uppercase;
    border-bottom: 1px solid rgba(56, 189, 248, 0.15);
    padding-bottom: 6px;
    margin-bottom: 1rem;
}

/* Image cards */
.img-card {
    background: #0f172a;
    border: 1px solid rgba(51, 65, 85, 0.8);
    border-radius: 12px;
    padding: 10px;
    height: 100%;
}
.img-card.query-card {
    border-color: rgba(56, 189, 248, 0.5);
    box-shadow: 0 0 20px rgba(56, 189, 248, 0.08);
}
.img-card.match-hit {
    border-color: rgba(74, 222, 128, 0.4);
}
.img-card.match-miss {
    border-color: rgba(248, 113, 113, 0.3);
}
.img-label {
    font-family: 'Space Mono', monospace;
    font-size: 0.65rem;
    color: #94a3b8;
    margin-bottom: 6px;
    letter-spacing: 1px;
}
.img-label .badge {
    display: inline-block;
    padding: 1px 7px;
    border-radius: 10px;
    font-size: 0.6rem;
    margin-left: 6px;
}
.badge-query { background: rgba(56,189,248,0.15); color: #38bdf8; border: 1px solid rgba(56,189,248,0.3); }
.badge-hit   { background: rgba(74,222,128,0.12); color: #4ade80; border: 1px solid rgba(74,222,128,0.3); }
.badge-miss  { background: rgba(248,113,113,0.12); color: #f87171; border: 1px solid rgba(248,113,113,0.3); }
.hamming-bar-wrap {
    margin-top: 6px;
    background: rgba(15,23,42,0.8);
    border-radius: 4px;
    height: 4px;
    overflow: hidden;
}
.hamming-bar {
    height: 4px;
    border-radius: 4px;
    background: linear-gradient(90deg, #4ade80, #38bdf8);
    transition: width 0.6s ease;
}
.label-pills {
    margin-top: 8px;
    display: flex;
    flex-wrap: wrap;
    gap: 4px;
}
.label-pill {
    background: rgba(99, 102, 241, 0.1);
    border: 1px solid rgba(99, 102, 241, 0.2);
    color: #a5b4fc;
    font-size: 0.6rem;
    padding: 2px 7px;
    border-radius: 20px;
    font-family: 'DM Sans', sans-serif;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #080d1a;
    border-right: 1px solid rgba(30, 41, 59, 0.8);
}
section[data-testid="stSidebar"] .stMarkdown p {
    color: #94a3b8;
    font-size: 0.82rem;
}
.sidebar-section {
    background: rgba(15, 23, 42, 0.8);
    border: 1px solid rgba(30, 41, 59, 1);
    border-radius: 10px;
    padding: 12px 14px;
    margin-bottom: 12px;
}
.sidebar-title {
    font-family: 'Space Mono', monospace;
    font-size: 0.65rem;
    color: #38bdf8;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-bottom: 10px;
}

/* Status indicator */
.status-dot {
    display: inline-block;
    width: 8px; height: 8px;
    border-radius: 50%;
    margin-right: 6px;
    animation: pulse 2s ease-in-out infinite;
}
.status-dot.green { background: #4ade80; box-shadow: 0 0 6px #4ade80; }
.status-dot.red   { background: #f87171; box-shadow: 0 0 6px #f87171; }
.status-dot.amber { background: #fbbf24; box-shadow: 0 0 6px #fbbf24; }
@keyframes pulse { 0%,100%{opacity:1} 50%{opacity:0.5} }

/* Hash viz */
.hash-grid {
    display: grid;
    grid-template-columns: repeat(32, 1fr);
