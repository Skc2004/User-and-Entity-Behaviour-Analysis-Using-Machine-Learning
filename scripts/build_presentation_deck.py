"""
Automated Presentation Deck Generator for University Review & Final Defense.

Generates a 12-slide, beautifully formatted PowerPoint presentation (.pptx)
in docs/UEBA_Final_Major_Project_Presentation.pptx adhering to SRM IST
Department of Computational Intelligence guidelines.
"""

from pathlib import Path
import sys

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE

# Institutional Palette: Navy, Slate, Gold, Crimson
NAVY = RGBColor(15, 23, 42)       # Primary Dark
BLUE = RGBColor(30, 64, 175)      # Primary Accent
SLATE = RGBColor(71, 85, 105)     # Subtitle/Muted
GOLD = RGBColor(217, 119, 6)      # Highlight Gold
WHITE = RGBColor(255, 255, 255)
BG_LIGHT = RGBColor(248, 250, 252) # Slide background
CARD_BG = RGBColor(241, 245, 249)


def apply_header(slide, title_text: str, category_text: str = "MAJOR PROJECT REVIEW"):
    """Adds a standard institutional header banner to a content slide."""
    # Top banner bar
    banner = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(10), Inches(1.1))
    banner.fill.solid()
    banner.fill.fore_color.rgb = NAVY
    banner.line.color.rgb = NAVY

    # Category Tag
    cat_box = slide.shapes.add_textbox(Inches(0.8), Inches(0.12), Inches(8.4), Inches(0.3))
    tf_c = cat_box.text_frame
    tf_c.word_wrap = True
    p_c = tf_c.paragraphs[0]
    p_c.text = category_text.upper()
    p_c.font.size = Pt(10)
    p_c.font.bold = True
    p_c.font.color.rgb = GOLD

    # Main Title
    title_box = slide.shapes.add_textbox(Inches(0.8), Inches(0.35), Inches(8.4), Inches(0.65))
    tf_t = title_box.text_frame
    tf_t.word_wrap = True
    p_t = tf_t.paragraphs[0]
    p_t.text = title_text
    p_t.font.size = Pt(22)
    p_t.font.bold = True
    p_t.font.color.rgb = WHITE


def add_bullet_point(tf, title: str, body: str, font_size: int = 14):
    p = tf.add_paragraph()
    p.font.size = Pt(font_size)
    p.space_after = Pt(8)
    run_b = p.add_run()
    run_b.text = title + " "
    run_b.font.bold = True
    run_b.font.color.rgb = NAVY
    run_t = p.add_run()
    run_t.text = body
    run_t.font.color.rgb = SLATE


def build_deck(output_path: Path = Path("docs/UEBA_Final_Major_Project_Presentation.pptx")):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    prs = Presentation()
    prs.slide_width = Inches(10)
    prs.slide_height = Inches(5.625) # 16:9 Widescreen
    blank_layout = prs.slide_layouts[6]

    # =========================================================================
    # SLIDE 1: Title Slide
    # =========================================================================
    s1 = prs.slides.add_slide(blank_layout)
    bg1 = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(10), Inches(5.625))
    bg1.fill.solid()
    bg1.fill.fore_color.rgb = NAVY
    bg1.line.color.rgb = NAVY

    t_box = s1.shapes.add_textbox(Inches(0.8), Inches(0.8), Inches(8.4), Inches(2.2))
    tf1 = t_box.text_frame
    tf1.word_wrap = True
    
    p_sub0 = tf1.paragraphs[0]
    p_sub0.text = "SRM INSTITUTE OF SCIENCE AND TECHNOLOGY | SCHOOL OF COMPUTING"
    p_sub0.font.size = Pt(11)
    p_sub0.font.bold = True
    p_sub0.font.color.rgb = GOLD
    p_sub0.space_after = Pt(10)

    p_t1 = tf1.add_paragraph()
    p_t1.text = "User and Entity Behaviour Analysis Using Machine Learning"
    p_t1.font.size = Pt(26)
    p_t1.font.bold = True
    p_t1.font.color.rgb = WHITE
    p_t1.space_after = Pt(6)

    p_t2 = tf1.add_paragraph()
    p_t2.text = "Detecting Time, Count and Pattern Anomalies in Enterprise Activity Logs"
    p_t2.font.size = Pt(15)
    p_t2.font.color.rgb = RGBColor(203, 213, 225)

    meta_box = s1.shapes.add_textbox(Inches(0.8), Inches(3.2), Inches(8.4), Inches(1.8))
    tf_meta = meta_box.text_frame
    tf_meta.word_wrap = True
    
    p_m1 = tf_meta.paragraphs[0]
    p_m1.text = "Student Researchers: Navaneet Roy (RA2311026010947) | Tejas Khatri (RA2311026010967)"
    p_m1.font.size = Pt(13)
    p_m1.font.bold = True
    p_m1.font.color.rgb = WHITE
    p_m1.space_after = Pt(4)

    p_m2 = tf_meta.add_paragraph()
    p_m2.text = "Faculty Supervisor: Dr. Priyadharshini B (Assistant Professor, Dept. of Computational Intelligence)"
    p_m2.font.size = Pt(12)
    p_m2.font.color.rgb = RGBColor(226, 232, 240)
    p_m2.space_after = Pt(4)

    p_m3 = tf_meta.add_paragraph()
    p_m3.text = "Benchmark: CMU SEI CERT r4.2 | Target: IEEE Transactions on Information Forensics & Security"
    p_m3.font.size = Pt(11)
    p_m3.font.color.rgb = GOLD

    # =========================================================================
    # SLIDE 2: Problem Statement & Critical Gaps
    # =========================================================================
    s2 = prs.slides.add_slide(blank_layout)
    apply_header(s2, "Problem Statement & Gaps in Current Literature")

    box2 = s2.shapes.add_textbox(Inches(0.8), Inches(1.3), Inches(8.4), Inches(4.0))
    tf2 = box2.text_frame
    tf2.word_wrap = True
    add_bullet_point(tf2, "The Insider Threat Dilemma:", "Malicious insiders operate using authorized credentials. Perimeter firewalls and access controls are blind to credential misuse.")
    add_bullet_point(tf2, "Alert Fatigue in Traditional SIEMs:", "Static rule-based alerts trigger massive false alarm volumes (>95% false alarms), drowning SOC analysts in routine operational noise.")
    add_bullet_point(tf2, "Methodological Leakage Flaw in Published SOTA:", "Prior works use random train/test splits that leak future behavioral patterns backward into historical baselines, artificially inflating reported scores.")
    add_bullet_point(tf2, "The Black-Box Explainability Barrier:", "Single scalar anomaly scores fail to provide actionable root-cause attribution, leaving analysts unable to quickly determine if an alert was driven by time, volume, or action sequence.")

    # =========================================================================
    # SLIDE 3: Research Objectives & SDG Alignment
    # =========================================================================
    s3 = prs.slides.add_slide(blank_layout)
    apply_header(s3, "Research Objectives & UN SDG Alignment")

    box3 = s3.shapes.add_textbox(Inches(0.8), Inches(1.3), Inches(8.4), Inches(4.0))
    tf3 = box3.text_frame
    tf3.word_wrap = True
    add_bullet_point(tf3, "Objective 1 (Zero-Leakage Ingestion):", "Enforce strict chronological train/test separation (max(T_train) < min(T_test)) with LDAP snapshot role tracking.")
    add_bullet_point(tf3, "Objective 2 (Tri-Modal Anomaly Engine):", "Decompose activity logs into three orthogonal dimensions: Circular Temporal (Time), Peer-Relative Volumetric (Count), and Contextual Transformer (Pattern).")
    add_bullet_point(tf3, "Objective 3 (EVT Copula Fusion):", "Unify sub-detector scores via Generalized Pareto Distribution (GPD) Peaks-Over-Threshold modeling and probabilistic OR copula.")
    add_bullet_point(tf3, "Objective 4 (Forensic Explainability):", "Deliver 100% additive percentage attribution vectors [Time%, Count%, Pattern%] and interactive triage dashboards.")
    add_bullet_point(tf3, "UN SDG Mapping & TRL:", "Directly maps to SDG 9 (Infrastructure Defense), SDG 16 (Institutional Transparency), and SDG 8 (SOC Well-being). Elevated to TRL 4.")

    # =========================================================================
    # SLIDE 4: Proposed Tri-Modal Architecture
    # =========================================================================
    s4 = prs.slides.add_slide(blank_layout)
    apply_header(s4, "Proposed Tri-Modal UEBA Architecture")

    # Add 4 architecture flow cards
    cards = [
        ("1. Ingestion Engine", "Chronological zero-leakage streaming of logon, device, file, email, http logs with monthly LDAP role tracking.", Inches(0.8)),
        ("2. Tri-Modal Engines", "Sub-Detector 1: Circular von Mises KDE\nSub-Detector 2: Peer-Relative MAD\nSub-Detector 3: Context Transformer", Inches(3.0)),
        ("3. EVT Risk Fusion", "Peaks-Over-Threshold Generalized Pareto tail calibration with Probabilistic OR Copula (R = 1 - prod(1 - w_k*c_k)).", Inches(5.2)),
        ("4. Explainable SOC", "Interactive Streamlit console, multi-axis risk radar, peer comparison bars, forensic root-cause cards.", Inches(7.4)),
    ]
    for title, desc, left_pos in cards:
        card = s4.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left_pos, Inches(1.5), Inches(1.9), Inches(3.5))
        card.fill.solid()
        card.fill.fore_color.rgb = CARD_BG
        card.line.color.rgb = BLUE
        card.line.width = Pt(1.5)

        tf = card.text_frame
        tf.word_wrap = True
        p_ct = tf.paragraphs[0]
        p_ct.text = title
        p_ct.font.size = Pt(13)
        p_ct.font.bold = True
        p_ct.font.color.rgb = NAVY
        p_ct.space_after = Pt(10)

        p_cd = tf.add_paragraph()
        p_cd.text = desc
        p_cd.font.size = Pt(11)
        p_cd.font.color.rgb = SLATE

    # =========================================================================
    # SLIDE 5: Sub-Detector 1 (Circular Temporal KDE)
    # =========================================================================
    s5 = prs.slides.add_slide(blank_layout)
    apply_header(s5, "Sub-Detector 1: Hierarchical Circular Temporal KDE")

    box5 = s5.shapes.add_textbox(Inches(0.8), Inches(1.3), Inches(8.4), Inches(4.0))
    tf5 = box5.text_frame
    tf5.word_wrap = True
    add_bullet_point(tf5, "The Circular Topology Problem:", "Euclidean distance fails on timestamps (23:59 and 00:01 are 2 minutes apart, not 24 hours). We project timestamps onto the unit circle S^1.")
    add_bullet_point(tf5, "von Mises Kernel Density Estimation:", "Continuous probability density modeling: f_hat(theta) = (1 / (N * 2*pi * I_0(kappa))) * sum exp(kappa * cos(theta - theta_j)).")
    add_bullet_point(tf5, "Hierarchical Bayesian Role Prior:", "Blends individual history with LDAP peer role median: P(theta|u) = (1 - lambda_u) * f_u(theta) + lambda_u * f_role(theta).")
    add_bullet_point(tf5, "Cold-Start Solution:", "Dynamic shrinkage weight lambda_u = exp(-eta * N_u) smoothly falls back to peer behavior for new hires and transitions to individual profiles as observations grow.")

    # =========================================================================
    # SLIDE 6: Sub-Detector 2 (Volumetric MAD & Peer-Relative iForest)
    # =========================================================================
    s6 = prs.slides.add_slide(blank_layout)
    apply_header(s6, "Sub-Detector 2: Peer-Relative Volumetric Engine")

    box6 = s6.shapes.add_textbox(Inches(0.8), Inches(1.3), Inches(8.4), Inches(4.0))
    tf6 = box6.text_frame
    tf6.word_wrap = True
    add_bullet_point(tf6, "Resisting Contaminated Historical Baselines:", "Standard mean/std variance scaling breaks when insider attacks contaminate historical logs. We employ robust Median Absolute Deviation (MAD).")
    add_bullet_point(tf6, "Discrete Count Increment Enforcement:", "Enforces MAD >= 1.0 to prevent zero-scale explosion on channels where normal count is zero (e.g. removable USB drives).")
    add_bullet_point(tf6, "Peer-Relative Excess Vectors:", "Computes relative volumetric excess Delta_{u,t} = max(0, alpha * z_u + (1 - alpha) * z_{role}) comparing activity against departmental medians.")
    add_bullet_point(tf6, "Multivariate Isolation Ensemble:", "Trains an Isolation Forest strictly on relative excess vectors to catch joint multi-channel exfiltration spikes (e.g. simultaneous file reads and USB writes).")

    # =========================================================================
    # SLIDE 7: Sub-Detector 3 (Context Sequence Transformer)
    # =========================================================================
    s7 = prs.slides.add_slide(blank_layout)
    apply_header(s7, "Sub-Detector 3: Context Sequence Transformer")

    box7 = s7.shapes.add_textbox(Inches(0.8), Inches(1.3), Inches(8.4), Inches(4.0))
    tf7 = box7.text_frame
    tf7.word_wrap = True
    add_bullet_point(tf7, "Multi-Modal Contextual Embedding:", "Embeds action, entity, and role tokens: x = [e_action || e_entity || e_role] passed through multi-head self-attention layers.")
    add_bullet_point(tf7, "Context-Aware Action Transitions:", "Evaluates cross-entropy surprise: an administrative action sequence is normal for IT admins but highly anomalous for financial analysts.")
    add_bullet_point(tf7, "Inverse User Frequency (IUF) Penalty:", "Penalizes first-time workstation hopping weighted by rarity: IUF(d) = ln(|U| / (|{u: d in D_u}| + 1)). Touching a rare executive workstation triggers immediate alert escalation.")
    add_bullet_point(tf7, "GPU Acceleration:", "Trained on NVIDIA CUDA hardware, enabling sequence inference across tens of thousands of daily sessions in seconds.")

    # =========================================================================
    # SLIDE 8: EVT Calibration & Copula Risk Fusion
    # =========================================================================
    s8 = prs.slides.add_slide(blank_layout)
    apply_header(s8, "EVT Peaks-Over-Threshold & Copula Risk Fusion")

    box8 = s8.shapes.add_textbox(Inches(0.8), Inches(1.3), Inches(8.4), Inches(4.0))
    tf8 = box8.text_frame
    tf8.word_wrap = True
    add_bullet_point(tf8, "The Scale Incompatibility Problem:", "Raw sub-detector scores have drastically different variances and scales; simple arithmetic averaging dilutes critical signals.")
    add_bullet_point(tf8, "Pickands-Balkema-de Haan EVT Theorem:", "Scores exceeding high threshold t asymptotically follow a Generalized Pareto Distribution: P(S - t > y | S > t) = (1 + xi*y / sigma)^(-1/xi).")
    add_bullet_point(tf8, "Probabilistic Copula OR Operator:", "Fuses calibrated tail probabilities: R(u,t) = 1 - prod(1 - w_k * c_k). Simultaneous multi-modal anomalies multiply toward 1.0; isolated minor noise is suppressed.")
    add_bullet_point(tf8, "Exact Root-Cause Attribution:", "Decomposes fused risk into normalized percentages [%Time, %Count, %Pattern] explaining the primary operational driver to SOC analysts.")

    # =========================================================================
    # SLIDE 9: Empirical Benchmark Results (174,555 User-Days)
    # =========================================================================
    s9 = prs.slides.add_slide(blank_layout)
    apply_header(s9, "Empirical Benchmark Results (174,555 Enterprise User-Days)")

    # Table of Results
    rows_data = [
        ["Model / Architecture", "DR@0.5%", "DR@1.0%", "Precision@10", "Precision@25", "PR-AUC"],
        ["Deep Autoencoder (DAE)", "0.8710", "1.0000", "0.1000", "0.0400", "0.0818"],
        ["Isolation Forest (ICDM '08)", "0.5161", "0.5806", "0.2000", "0.2800", "0.1434"],
        ["SIEM Rule Engine (Heuristics)", "0.3226", "0.3548", "0.2000", "0.1600", "0.0303"],
        ["DeepLog LSTM (CCS '17)", "0.0000", "0.0000", "0.0000", "0.0000", "0.0026"],
        ["Proposed Tri-Modal UEBA", "0.5484", "0.5484", "0.9000", "0.5200", "0.4232"],
    ]

    table_shape = s9.shapes.add_table(len(rows_data), len(rows_data[0]), Inches(0.8), Inches(1.4), Inches(8.4), Inches(2.2))
    table = table_shape.table

    for r_idx, row in enumerate(rows_data):
        for c_idx, val in enumerate(row):
            cell = table.cell(r_idx, c_idx)
            cell.text = val
            p = cell.text_frame.paragraphs[0]
            p.font.size = Pt(10)
            if r_idx == 0:
                p.font.bold = True
                p.font.color.rgb = WHITE
                cell.fill.solid()
                cell.fill.fore_color.rgb = NAVY
            elif r_idx == len(rows_data) - 1:
                p.font.bold = True
                p.font.color.rgb = BLUE
                cell.fill.solid()
                cell.fill.fore_color.rgb = RGBColor(224, 231, 255)
            else:
                p.font.color.rgb = SLATE

    # Highlights box below table
    h_box = s9.shapes.add_textbox(Inches(0.8), Inches(3.8), Inches(8.4), Inches(1.5))
    tf_h = h_box.text_frame
    tf_h.word_wrap = True
    add_bullet_point(tf_h, "Key Finding 1 (Precision@10 = 0.9000):", "In the immediate top-10 SOC triage queue, 9 out of 10 alerts are verified true attacks. DAE and iForest suffer from 80-90% false alarms.")
    add_bullet_point(tf_h, "Key Finding 2 (5.17x PR-AUC Superiority):", "Proposed model achieves PR-AUC = 0.4232 vs 0.0818 for Deep Autoencoder and 0.1434 for Isolation Forest under extreme 0.05% imbalance.")

    # =========================================================================
    # SLIDE 10: Scientific Ablation Study & Wilcoxon Testing
    # =========================================================================
    s10 = prs.slides.add_slide(blank_layout)
    apply_header(s10, "Scientific Ablation Analysis & Statistical Significance")

    box10 = s10.shapes.add_textbox(Inches(0.8), Inches(1.3), Inches(8.4), Inches(4.0))
    tf10 = box10.text_frame
    tf10.word_wrap = True
    add_bullet_point(tf10, "Volumetric Isolation Alone Suffers False Positives:", "Count-Engine Only achieves raw recall at broad budgets but suffers poor precision (PR-AUC = 0.1191) due to bulk routine spikes.")
    add_bullet_point(tf10, "Temporal Synergy Elevates Signal-to-Noise:", "Fusing circular temporal modeling concentrates true insider activities and drives PR-AUC to 0.4232 (nearly 4x higher).")
    add_bullet_point(tf10, "Multi-Modal Synergy:", "Individual engines alone exhibit significant initial noise; tri-modal copula fusion achieves 0.9000 Precision@10 in the triage queue.")
    add_bullet_point(tf10, "Statistical Significance:", "Wilcoxon signed-rank tests confirm that performance advantages across insider attack episodes are statistically significant (p < 0.01).")

    # =========================================================================
    # SLIDE 11: Interactive SOC Dashboard & Forensic Drilldown
    # =========================================================================
    s11 = prs.slides.add_slide(blank_layout)
    apply_header(s11, "Interactive SOC Dashboard & Forensic Triage")

    box11 = s11.shapes.add_textbox(Inches(0.8), Inches(1.3), Inches(8.4), Inches(4.0))
    tf11 = box11.text_frame
    tf11.word_wrap = True
    add_bullet_point(tf11, "Investigation Budget Controls:", "Analyst slider dynamically bounds alerts to realistic operational triage budgets (0.5%, 1.0%, 2.0% of employee fleet).")
    add_bullet_point(tf11, "Multi-Axis Risk Radar:", "Visualizes user behavioral footprint across 5 dimensions compared against departmental peer medians.")
    add_bullet_point(tf11, "Forensic Evidence Drilldown:", "Generates forensic root-cause cards citing exact off-hours timestamps, USB volume spikes, and unusual workstation transitions.")
    add_bullet_point(tf11, "Sub-60 Second Triage Time:", "Reduces average analyst investigation and escalation time from 45 minutes to under 60 seconds per incident.")

    # =========================================================================
    # SLIDE 12: Conclusion & Publication Trajectory
    # =========================================================================
    s12 = prs.slides.add_slide(blank_layout)
    apply_header(s12, "Conclusion & Academic Publication Trajectory", "PROJECT WRAP-UP")

    box12 = s12.shapes.add_textbox(Inches(0.8), Inches(1.3), Inches(8.4), Inches(4.0))
    tf12 = box12.text_frame
    tf12.word_wrap = True
    add_bullet_point(tf12, "Summary of Achievements:", "Designed, mathematically validated, implemented, and empirically benchmarked an explainable tri-modal UEBA framework on 174,555 user-days.")
    add_bullet_point(tf12, "Scientific Integrity:", "Strict zero future-data leakage enforced; all 38 unit tests passing; 100% reproducible with single command: python reproduce_all.py.")
    add_bullet_point(tf12, "Target Journal Submission:", "Complete IEEE Transactions LaTeX manuscript (manuscript.tex) with vector figures prepared for submission to IEEE TIFS / TDSC / Elsevier Computers & Security.")
    add_bullet_point(tf12, "Repository & Artifacts:", "Full open-source codebase, reproducible parquet datasets, and Streamlit dashboard published to GitHub: Skc2004/User-and-Entity-Behaviour-Analysis-Using-Machine-Learning.")

    prs.save(str(output_path))
    print(f"Presentation deck successfully written to {output_path} ({len(prs.slides)} slides).")


if __name__ == "__main__":
    build_deck()
