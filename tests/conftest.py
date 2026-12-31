"""Keep the offline suite independent of the observatory database."""

from seismon.config import app

# Set this before importing seismon.models, which initializes Flask-SQLAlchemy.
app.config.update(SQLALCHEMY_DATABASE_URI="sqlite://", SQLALCHEMY_BINDS={})
