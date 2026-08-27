"""
schemas.py
==========
Pydantic request/response models for the Loan Approval Prediction API.
"""

from enum import Enum
from pydantic import BaseModel, Field, field_validator


class GenderEnum(str, Enum):
    male = "Male"
    female = "Female"


class MaritalStatusEnum(str, Enum):
    married = "Married"
    single = "Single"


class EducationEnum(str, Enum):
    graduate = "Graduate"
    not_graduate = "Not Graduate"


class PropertyAreaEnum(str, Enum):
    urban = "Urban"
    semiurban = "Semiurban"
    rural = "Rural"


class EmploymentStatusEnum(str, Enum):
    full_time = "Full-Time"
    part_time = "Part-Time"
    self_employed = "Self-Employed"
    unemployed = "Unemployed"


class LoanPurposeEnum(str, Enum):
    home = "Home"
    education = "Education"
    business = "Business"
    personal = "Personal"
    car = "Car"


class EmployerCategoryEnum(str, Enum):
    private = "Private"
    government = "Government"
    mnc = "MNC"
    startup = "Startup"


class LoanApplicationRequest(BaseModel):
    """Input payload for POST /predict. Mirrors the exact feature set the
    trained pipeline was fit on (see notebooks/train_model.py)."""

    gender: GenderEnum = Field(..., description="Applicant's gender")
    marital_status: MaritalStatusEnum = Field(..., description="Marital status")
    education_level: EducationEnum = Field(..., description="Education level")
    applicant_income: float = Field(..., gt=0, le=1_000_000, description="Monthly applicant income")
    coapplicant_income: float = Field(0, ge=0, le=1_000_000, description="Monthly co-applicant income")
    credit_score: float = Field(..., ge=300, le=900, description="Credit score (300-900)")
    dti_ratio: float = Field(..., ge=0, le=1, description="Debt-to-income ratio (0-1)")
    savings: float = Field(0, ge=0, le=10_000_000, description="Total savings")
    property_area: PropertyAreaEnum = Field(..., description="Property area type")
    employment_status: EmploymentStatusEnum = Field(..., description="Employment status")
    loan_purpose: LoanPurposeEnum = Field(..., description="Purpose of the loan")
    employer_category: EmployerCategoryEnum = Field(..., description="Employer category")

    @field_validator("applicant_income", "coapplicant_income", "credit_score", "savings")
    @classmethod
    def must_be_finite(cls, v):
        if v is None:
            raise ValueError("Value cannot be null")
        return v

    class Config:
        json_schema_extra = {
            "example": {
                "gender": "Male",
                "marital_status": "Married",
                "education_level": "Graduate",
                "applicant_income": 6000,
                "coapplicant_income": 2000,
                "credit_score": 750,
                "dti_ratio": 0.25,
                "savings": 20000,
                "property_area": "Urban",
                "employment_status": "Full-Time",
                "loan_purpose": "Home",
                "employer_category": "Private",
            }
        }


class PredictionResponse(BaseModel):
    prediction: str = Field(..., description="'Approved' or 'Rejected'")
    probability: float = Field(..., description="Model probability of approval (0-1)")
    risk_level: str = Field(..., description="Low / Medium / High risk band")


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool


class RootResponse(BaseModel):
    message: str
    status: str
    version: str
