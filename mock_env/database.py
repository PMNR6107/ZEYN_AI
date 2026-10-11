"""
Mock Application Database Layer
Stores persisted business data (e.g. VendorApplication) for the mock environment.
"""

from datetime import datetime, timezone
import os
import sys
import uuid
from dotenv import load_dotenv

load_dotenv()

# On Windows, ensure installed PostgreSQL libpq DLLs are discoverable and AppLocker-safe
if sys.platform == "win32":
    for pg_bin in [
        r"C:\Program Files\PostgreSQL\18\bin",
        r"C:\Program Files\PostgreSQL\17\bin",
        r"C:\Program Files\PostgreSQL\16\bin",
    ]:
        if os.path.exists(pg_bin) and pg_bin not in os.environ.get("PATH", ""):
            os.environ["PATH"] = pg_bin + ";" + os.environ.get("PATH", "")
            try:
                os.add_dll_directory(pg_bin)
            except Exception:
                pass
            break
    os.environ.setdefault("PSYCOPG_IMPL", "python")

from sqlalchemy import Column, DateTime, Integer, String, create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

DEFAULT_MOCK_DB_URL = os.getenv("MOCK_DATABASE_URL", "postgresql+psycopg://postgres:postgres@localhost:5432/zeyn_mock")
FALLBACK_MOCK_SQLITE_URL = os.getenv("FALLBACK_MOCK_SQLITE_URL", "sqlite:///./zeyn_mock.db")


class MockBase(DeclarativeBase):
    pass


class VendorApplication(MockBase):
    __tablename__ = "vendor_applications"

    id = Column(Integer, primary_key=True, autoincrement=True)
    reference_id = Column(String(32), unique=True, index=True, nullable=False)
    company_name = Column(String(255), nullable=False)
    tax_id = Column(String(64), nullable=False)
    email = Column(String(255), nullable=False)
    service_tier = Column(String(64), nullable=False)
    status = Column(String(64), default="PENDING_REVIEW", nullable=False)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)


class Employee(MockBase):
    __tablename__ = "employees"

    id = Column(Integer, primary_key=True, autoincrement=True)
    employee_id = Column(Integer, unique=True, index=True, nullable=False)
    full_name = Column(String(255), nullable=False)
    department = Column(String(64), nullable=False)
    email = Column(String(255), nullable=False)


class EmployeeProfileUpdate(MockBase):
    __tablename__ = "employee_profile_updates"

    id = Column(Integer, primary_key=True, autoincrement=True)
    update_id = Column(String(32), unique=True, index=True, nullable=False)
    employee_id = Column(Integer, index=True, nullable=False)
    department = Column(String(64), nullable=False)
    effective_date = Column(String(32), nullable=False)
    manager_email = Column(String(255), nullable=False)
    notes = Column(String(1000), nullable=True)
    status = Column(String(64), default="APPLIED", nullable=False)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)


class AuditMailboxRecord(MockBase):
    __tablename__ = "audit_mailbox_records"

    id = Column(Integer, primary_key=True, autoincrement=True)
    message_id = Column(String(64), unique=True, index=True, nullable=False)
    recipient = Column(String(255), nullable=False)
    sender = Column(String(255), nullable=False)
    subject = Column(String(255), nullable=False)
    body = Column(String(2000), nullable=False)
    status = Column(String(64), default="DISPATCH_VERIFIED", nullable=False)
    payload_checksum = Column(String(64), nullable=True)
    received_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)


class CalendarEventRecord(MockBase):
    __tablename__ = "calendar_event_records"

    id = Column(Integer, primary_key=True, autoincrement=True)
    event_id = Column(String(64), unique=True, index=True, nullable=False)
    title = Column(String(255), nullable=False)
    start_time = Column(String(64), nullable=False)
    end_time = Column(String(64), nullable=False)
    attendees = Column(String(1000), nullable=False)
    location = Column(String(255), default="Virtual / Zoom", nullable=False)
    status = Column(String(64), default="CONFIRMED", nullable=False)
    created_at = Column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False)


ALLOWED_DEPARTMENTS = ["Engineering", "Sales", "Marketing", "Operations", "HR", "Finance"]


def seed_employees_if_empty(session: Session) -> int:
    """Pre-seeds standard employee lookup directory (IDs 1001-1050) for benchmark validation."""
    count = session.query(Employee).count()
    if count >= 50:
        return 0
    dept_cycle = ["Engineering", "Sales", "Marketing", "Operations", "HR", "Finance"]
    seeded = 0
    for i in range(1, 51):
        emp_id = 1000 + i
        if not session.query(Employee).filter_by(employee_id=emp_id).first():
            emp = Employee(
                employee_id=emp_id,
                full_name=f"Employee {emp_id}",
                department=dept_cycle[i % len(dept_cycle)],
                email=f"emp_{emp_id}@enterprise.corp"
            )
            session.add(emp)
            seeded += 1
    session.commit()
    return seeded


def get_mock_engine(db_url: str = None):
    url = db_url or DEFAULT_MOCK_DB_URL
    try:
        engine = create_engine(url, echo=False)
        with engine.connect() as conn:
            pass
        return engine
    except Exception as e:
        if "postgresql" in url:
            return create_engine(FALLBACK_MOCK_SQLITE_URL, echo=False)
        raise e


_mock_engine = None
_MockSessionFactory = None


def init_mock_db(db_url: str = None) -> sessionmaker[Session]:
    global _mock_engine, _MockSessionFactory
    _mock_engine = get_mock_engine(db_url)
    MockBase.metadata.create_all(_mock_engine)
    _MockSessionFactory = sessionmaker(bind=_mock_engine, expire_on_commit=False)
    
    # Ensure standard lookup records exist
    session = _MockSessionFactory()
    try:
        seed_employees_if_empty(session)
    finally:
        session.close()
        
    return _MockSessionFactory


def get_mock_session(db_url: str = None) -> Session:
    global _MockSessionFactory
    if _MockSessionFactory is None:
        init_mock_db(db_url)
    return _MockSessionFactory()


def reset_mock_db(db_url: str = None) -> int:
    """
    Purges all rows from vendor_applications, employee_profile_updates, audit_mailbox_records,
    and calendar_event_records to ensure total database isolation between benchmark trial batches.
    Maintains directory lookup data (employees) and re-seeds if empty.
    Returns total number of mutation rows deleted.
    """
    session = get_mock_session(db_url)
    try:
        deleted_v = session.query(VendorApplication).delete()
        deleted_e = session.query(EmployeeProfileUpdate).delete()
        deleted_m = session.query(AuditMailboxRecord).delete()
        deleted_c = session.query(CalendarEventRecord).delete()
        seed_employees_if_empty(session)
        session.commit()
        return deleted_v + deleted_e + deleted_m + deleted_c
    except Exception as e:
        session.rollback()
        raise e
    finally:
        session.close()

