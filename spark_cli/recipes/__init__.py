"""Deterministic Recipe Engine for Spark CLI (Stage 7A)."""

from spark_cli.recipes.attendance_form import AttendanceFormRecipe
from spark_cli.recipes.base import Recipe, RecipeInput, RecipeResult
from spark_cli.recipes.data_scraper import DataScraperRecipe
from spark_cli.recipes.forms.google_form import GoogleFormRecipe, resume_google_form_run
from spark_cli.recipes.loader import (
    YamlInputSpec,
    YamlLocatorSpec,
    YamlRecipe,
    YamlRecipeSpec,
    YamlStepSpec,
    discover_user_recipes,
    load_yaml_recipe,
    validate_yaml_recipe_file,
)
from spark_cli.recipes.locators import (
    find_by_label,
    find_by_placeholder,
    find_by_role_and_name,
    find_by_text,
    force_english_url,
    resolve_locator,
)
from spark_cli.recipes.page_summarizer import PageSummarizerRecipe
from spark_cli.recipes.progress import (
    RecipeProgress,
    RecipeStepProgress,
    load_progress,
    save_progress,
)
from spark_cli.recipes.quiz_from_pdf import QuizFromPdfRecipe
from spark_cli.recipes.youtube_upload import YouTubeUploadRecipe
from spark_cli.recipes.registry import (
    extract_recipe_inputs,
    get_builtin_recipes,
    get_recipe_by_name,
    index_recipes_in_rag,
    list_all_recipes,
    match_recipe,
)
from spark_cli.recipes.runner import (
    confirm_recipe_inputs,
    run_recipe,
    try_route_and_run_recipe,
)
from spark_cli.recipes.steps import Step, StepResult, execute_recipe_steps, run_step

__all__ = [
    "AttendanceFormRecipe",
    "DataScraperRecipe",
    "GoogleFormRecipe",
    "PageSummarizerRecipe",
    "QuizFromPdfRecipe",
    "Recipe",
    "RecipeInput",
    "RecipeProgress",
    "RecipeResult",
    "RecipeStepProgress",
    "Step",
    "StepResult",
    "YouTubeUploadRecipe",
    "YamlInputSpec",
    "YamlLocatorSpec",
    "YamlRecipe",
    "YamlRecipeSpec",
    "YamlStepSpec",
    "confirm_recipe_inputs",
    "discover_user_recipes",
    "execute_recipe_steps",
    "extract_recipe_inputs",
    "find_by_label",
    "find_by_placeholder",
    "find_by_role_and_name",
    "find_by_text",
    "force_english_url",
    "get_builtin_recipes",
    "get_recipe_by_name",
    "index_recipes_in_rag",
    "list_all_recipes",
    "load_progress",
    "load_yaml_recipe",
    "match_recipe",
    "resolve_locator",
    "resume_google_form_run",
    "run_recipe",
    "run_step",
    "save_progress",
    "try_route_and_run_recipe",
    "validate_yaml_recipe_file",
]
