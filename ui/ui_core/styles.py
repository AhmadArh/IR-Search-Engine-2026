CUSTOM_CSS = """
.hero {
    border-radius: 18px;
    padding: 22px 26px;
    margin-bottom: 18px;
    background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 55%, #2563eb 100%);
    color: white;
    box-shadow: 0 8px 24px rgba(15, 23, 42, 0.18);
}
.hero h1 {
    margin: 0 0 6px 0;
    font-size: 30px;
    font-weight: 800;
}
.hero p {
    margin: 0;
    color: #dbeafe;
    font-size: 15px;
    line-height: 1.6;
}
.stats-row {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
    margin-bottom: 18px;
}
.stat-card {
    border: 1px solid #e5e7eb;
    border-radius: 14px;
    background: #ffffff;
    padding: 14px 16px;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.04);
}
.stat-label {
    color: #64748b;
    font-size: 12px;
    font-weight: 700;
    text-transform: uppercase;
    margin-bottom: 4px;
}
.stat-value {
    color: #0f172a;
    font-size: 18px;
    font-weight: 800;
}
.section-title-ui {
    font-size: 18px;
    font-weight: 800;
    color: #111827;
    margin-bottom: 8px;
}
.section-note-ui {
    font-size: 13px;
    color: #64748b;
    margin-bottom: 12px;
    line-height: 1.5;
}
.result-card {
    border: 1px solid #e5e7eb;
    border-radius: 14px;
    padding: 16px;
    margin-bottom: 14px;
    background: #ffffff;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.05);
}
.card-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    margin-bottom: 10px;
}
.rank-title {
    font-size: 18px;
    font-weight: 700;
    color: #1f2937;
}
.doc-id {
    font-size: 14px;
    color: #374151;
    background: #f3f4f6;
    padding: 5px 9px;
    border-radius: 999px;
    font-family: monospace;
}
.badges {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 12px;
}
.badge {
    display: inline-block;
    font-size: 12px;
    color: #1d4ed8;
    background: #eff6ff;
    border: 1px solid #bfdbfe;
    border-radius: 999px;
    padding: 4px 8px;
    font-family: monospace;
}
.primary-badge {
    color: #065f46;
    background: #ecfdf5;
    border-color: #a7f3d0;
    font-weight: 700;
}
.raw-text-title {
    font-size: 13px;
    font-weight: 700;
    color: #4b5563;
    margin-bottom: 6px;
}
.raw-text {
    font-size: 15px;
    line-height: 1.65;
    color: #111827;
    background: #f9fafb;
    padding: 12px;
    border-radius: 10px;
    border: 1px solid #f3f4f6;
    white-space: pre-wrap;
}
.subtitle {
    font-size: 12px;
    color: #6b7280;
    margin-top: 3px;
}
.info-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 10px;
    margin: 12px 0;
}
.info-item {
    border: 1px solid #e5e7eb;
    background: #f8fafc;
    border-radius: 10px;
    padding: 10px;
}
.info-label {
    display: block;
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    color: #64748b;
    margin-bottom: 4px;
}
.info-value {
    display: block;
    font-size: 13px;
    color: #0f172a;
    font-family: monospace;
    overflow-wrap: anywhere;
}
.strategy-box, .why-box {
    border-left: 4px solid #93c5fd;
    background: #eff6ff;
    padding: 10px 12px;
    border-radius: 10px;
    margin-bottom: 10px;
}
.why-box {
    border-left-color: #a7f3d0;
    background: #ecfdf5;
}
.section-title {
    font-size: 13px;
    font-weight: 800;
    color: #1f2937;
    margin-bottom: 4px;
}
.strategy-text, .why-text {
    font-size: 13px;
    color: #334155;
    line-height: 1.5;
}
.show-more-box {
    margin-top: 12px;
    border: 1px solid #e5e7eb;
    border-radius: 10px;
    background: #f8fafc;
    padding: 0;
}
.show-more-box summary {
    cursor: pointer;
    user-select: none;
    padding: 10px 12px;
    font-size: 13px;
    font-weight: 700;
    color: #2563eb;
    list-style: none;
}
.show-more-box summary::-webkit-details-marker {
    display: none;
}
.show-more-box summary::after {
    content: " ▼";
    font-size: 11px;
    color: #64748b;
}
.show-more-box[open] summary::after {
    content: " ▲";
}
.show-more-box[open] {
    padding-bottom: 10px;
}
.show-more-box .info-grid,
.show-more-box .strategy-box,
.show-more-box .why-box {
    margin-left: 12px;
    margin-right: 12px;
}
.empty-box {
    border: 1px dashed #cbd5e1;
    border-radius: 12px;
    padding: 16px;
    background: #f8fafc;
    color: #475569;
}
.arch-box {
    border: 1px solid #e5e7eb;
    border-radius: 14px;
    background: #ffffff;
    padding: 16px;
    margin-bottom: 12px;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.04);
}
.arch-title {
    font-weight: 800;
    color: #1e3a8a;
    margin-bottom: 6px;
}
.arch-flow {
    font-family: monospace;
    background: #f8fafc;
    padding: 12px;
    border-radius: 10px;
    border: 1px solid #e5e7eb;
    white-space: pre-wrap;
}
@media (max-width: 900px) {
    .stats-row, .info-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}
"""
