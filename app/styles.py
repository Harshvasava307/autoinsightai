APP_STYLE = """
QMainWindow, QWidget {
    background: #F4F6FA;
    color: #172033;
    font-family: 'Segoe UI';
    font-size: 10pt;
}
QLabel#title { font-size: 25pt; font-weight: 700; color: #172033; }
QLabel#subtitle { color: #69758A; font-size: 10pt; }
QLabel#status {
    background: #E9EFFB; color: #284A83;
    border: 1px solid #D6E1F5; border-radius: 8px; padding: 11px;
}
QLabel#footer { color: #8792A5; font-size: 8pt; font-weight: 600; }
QPushButton {
    background: #FFFFFF; border: 1px solid #D8DFEA;
    border-radius: 8px; padding: 9px 14px; font-weight: 600;
}
QPushButton:hover { background: #EDF3FF; }
QPushButton#primaryButton {
    background: #2457D6; color: white; border: none;
    padding: 11px 17px;
}
QPushButton#primaryButton:hover { background: #1948BC; }
QComboBox, QPlainTextEdit, QTableWidget {
    background: white; border: 1px solid #DCE2EC; border-radius: 8px;
    padding: 7px; selection-background-color: #DCE8FF;
}
QTabWidget::pane { border: 1px solid #DCE2EC; border-radius: 8px; background: white; }
QTabBar::tab {
    background: #E9EDF4; padding: 10px 18px; margin-right: 4px;
    border-top-left-radius: 7px; border-top-right-radius: 7px;
}
QTabBar::tab:selected { background: white; color: #2457D6; font-weight: 700; }
QHeaderView::section {
    background: #F0F3F8; color: #39465B; padding: 8px;
    border: none; border-bottom: 1px solid #DCE2EC; font-weight: 600;
}
"""
