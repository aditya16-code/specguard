---
doc_id: pydantic-guide
title: Pydantic Guide
version: v2.x
effective_date: 2024-01-01
status: active
---

# Pydantic Guide

Source: Pydantic v1 to v2 migration rename table, https://www.pyblog.in/pydantic-v1-to-v2-migration-guide/

## Converting Model to Dict

In Pydantic v2, the method to convert a model to a dictionary is model_dump(). Example: user.model_dump() returns the model fields as a dictionary.

## Converting Model to JSON

In Pydantic v2, the method to convert a model to a JSON string is model_dump_json(). Example: user.model_dump_json() returns a JSON string.

## Parsing a Dictionary

In Pydantic v2, the method to create a model from a dictionary is model_validate(). Example: User.model_validate(data).

## Parsing JSON

In Pydantic v2, the method to create a model from JSON text is model_validate_json(). Example: User.model_validate_json(json_string).

## JSON Schema

In Pydantic v2, the method to get the JSON schema of a model is model_json_schema(). Example: User.model_json_schema() returns the schema dictionary.

## Validators

In Pydantic v2, the decorator to validate a field is @field_validator. Example: @field_validator('name') above a classmethod validates the name field.

## Root Validators

In Pydantic v2, the decorator to validate the whole model is @model_validator.

## Validating Function Arguments

In Pydantic v2, the decorator to validate function arguments is @validate_call.

## Model Configuration

In Pydantic v2, model configuration uses model_config = ConfigDict(...). Example: model_config = ConfigDict(from_attributes=True).

## ORM Mode

In Pydantic v2, set from_attributes=True in model_config to create models from ORM objects, and use model_validate() to parse an ORM object.

## Base Settings

In Pydantic v2, BaseSettings is imported from pydantic_settings. Example: from pydantic_settings import BaseSettings.

## Optional Fields

In Pydantic v2, a field annotated Optional is required but may be None. It no longer gets an implicit default, so write Optional[int] = None for a default.

## Population by Field Name

In Pydantic v2, the config option to populate fields by name is populate_by_name=True in model_config.

## Stripping Whitespace

In Pydantic v2, the config option to strip whitespace from strings is str_strip_whitespace=True in model_config.

## Validating Defaults

In Pydantic v2, the config option to validate default values is validate_default=True in model_config.

## Immutable Models

In Pydantic v2, the config option to make a model immutable is frozen=True in model_config.

## Schema Extra

In Pydantic v2, the config option to add extra JSON schema information is json_schema_extra in model_config.

## Field Regex

In Pydantic v2, the Field parameter for a regex pattern is pattern. Example: Field(pattern='^a+$').

## Minimum Items

In Pydantic v2, the Field parameter for minimum list items is min_length. Example: Field(min_length=1).

## Copying a Model

In Pydantic v2, the method to copy a model instance is model_copy(). Example: user.model_copy() creates a copy.
