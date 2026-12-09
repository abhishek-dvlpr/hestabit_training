from typing import Literal

from pydantic import BaseModel, Field


class Passenger(BaseModel):
    # Raw passenger details, same column names as final.csv
    Pclass: Literal[1, 2, 3] = Field(description="Ticket class: 1, 2 or 3")
    Name: str = Field(min_length=3, description='Format: "Surname, Title. First names"')
    Sex: Literal["male", "female"]
    Age: float = Field(gt=0, le=100)
    SibSp: int = Field(ge=0, le=10, description="Siblings / spouses aboard")
    Parch: int = Field(ge=0, le=10, description="Parents / children aboard")
    Fare: float = Field(ge=0, le=600)
    Embarked: Literal["S", "C", "Q"] = Field(description="Port: S, C or Q")
    Has_Cabin: Literal[0, 1] = Field(description="1 if a cabin number was recorded")

    model_config = {
        "json_schema_extra": {
            "example": {
                "Pclass": 3, "Name": "Braund, Mr. Owen Harris", "Sex": "male",
                "Age": 22, "SibSp": 1, "Parch": 0, "Fare": 7.25,
                "Embarked": "S", "Has_Cabin": 0,
            }
        }
    }


class PredictionResponse(BaseModel):
    request_id: str
    model_version: str
    survived: int                 # 1 = survived, 0 = did not
    survival_probability: float