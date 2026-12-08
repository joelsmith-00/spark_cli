"""Read-only Google Classroom downloader built on the Stage 7.5B queue engine (Stage 8F-1)."""

from spark_cli.classroom.downloader import (
    CLASSROOM_URL,
    ClassroomAttachment,
    ClassroomCourse,
    ClassroomDownloadRecipe,
    assert_classroom_read_only,
    download_classroom_items,
    enumerate_classwork,
    is_executable_bytes,
    is_executable_filename,
    list_classes,
    match_classroom_class,
    resolve_classroom_dest,
    resume_classroom_queue,
)

__all__ = [
    "CLASSROOM_URL",
    "ClassroomAttachment",
    "ClassroomCourse",
    "ClassroomDownloadRecipe",
    "assert_classroom_read_only",
    "download_classroom_items",
    "enumerate_classwork",
    "is_executable_bytes",
    "is_executable_filename",
    "list_classes",
    "match_classroom_class",
    "resolve_classroom_dest",
    "resume_classroom_queue",
]
