---
doc_id: pydantic-guide
title: Pydantic Guide
version: v1.10
effective_date: 2023-01-01
status: superseded
---

# Pydantic Guide

Source: Pydantic v1 to v2 migration rename table, https://www.pyblog.in/pydantic-v1-to-v2-migration-guide/

## Converting Model to Dict

In Pydantic v1, the method to convert a model to a dictionary is dict(). Example: user.dict() returns the model fields as a dictionary.

## Converting Model to JSON

In Pydantic v1, the method to convert a model to a JSON string is json(). Example: user.json() returns a JSON string.

## Parsing a Dictionary

In Pydantic v1, the method to create a model from a dictionary is parse_obj(). Example: User.parse_obj(data).

## Parsing JSON

In Pydantic v1, the method to create a model from JSON text is parse_raw(). Example: User.parse_raw(json_string).

## JSON Schema

In Pydantic v1, the method to get the JSON schema of a model is schema(). Example: User.schema() returns the schema dictionary.

## Validators

In Pydantic v1, the decorator to validate a field is @validator. Example: @validator('name') above a classmethod validates the name field.

## Root Validators

In Pydantic v1, the decorator to validate the whole model is @root_validator.

## Validating Function Arguments

In Pydantic v1, the decorator to validate function arguments is @validate_arguments.

## Model Configuration

In Pydantic v1, model configuration uses an inner class Config. Example: class Config with orm_mode = True inside the model.

## ORM Mode

In Pydantic v1, set orm_mode = True in class Config to create models from ORM objects, and use from_orm() to parse an ORM object.

## Base Settings

In Pydantic v1, BaseSettings is imported from pydantic. Example: from pydantic import BaseSettings.

## Optional Fields

In Pydantic v1, a field annotated Optional gets an implicit default of None even without an explicit default.

## Population by Field Name

In Pydantic v1, the config option to populate fields by name is allow_population_by_field_name = True in class Config.

## Stripping Whitespace

In Pydantic v1, the config option to strip whitespace from strings is anystr_strip_whitespace = True in class Config.

## Validating Defaults

In Pydantic v1, the config option to validate default values is validate_all = True in class Config.

## Immutable Models

In Pydantic v1, the config option to make a model immutable is allow_mutation = False in class Config.

## Schema Extra

In Pydantic v1, the config option to add extra JSON schema information is schema_extra in class Config.

## Field Regex

In Pydantic v1, the Field parameter for a regex pattern is regex. Example: Field(regex='^a+$').

## Minimum Items

In Pydantic v1, the Field parameter for minimum list items is min_items. Example: Field(min_items=1).

## Copying a Model

In Pydantic v1, the method to copy a model instance is copy(). Example: user.copy() creates a copy.
