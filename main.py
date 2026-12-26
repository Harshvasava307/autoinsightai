import sys
from PySide6.QtWidgets import QApplication

from core.config import APP_NAME, APP_VERSION
from core.logging_config import install_exception_hook, setup_logging
from app.main_window import MainWindow


def main():
    logger = setup_logging()
    install_exception_hook(logger)
    logger.info("Launching %s v%s", APP_NAME, APP_VERSION)

    app = QApplication(sys.argv)
    app.setApplicationName("AutoInsight AI")
    app.setApplicationVersion(APP_VERSION)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
