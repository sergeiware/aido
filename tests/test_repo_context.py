"""Tests for repo context generator — skeleton extraction."""

import pytest

from aido.shared.repo_context import (
    _extract_python_skeleton,
    _extract_rust_skeleton,
    _extract_typescript_skeleton,
    generate_repo_skeleton,
)


@pytest.fixture
def tmp_rust_file(tmp_path):
    """Create a sample Rust file."""
    f = tmp_path / "lib.rs"
    f.write_text("""
use std::collections::HashMap;

pub struct Registry<T> {
    items: HashMap<String, T>,
    count: usize,
}

impl<T> Registry<T> {
    pub fn new() -> Self {
        Self {
            items: HashMap::new(),
            count: 0,
        }
    }

    pub fn register(&mut self, name: String, item: T) {
        self.items.insert(name, item);
        self.count += 1;
    }

    fn internal_helper(&self) -> bool {
        true
    }
}

pub trait Producible {
    fn produce(&self) -> f64;
    fn name(&self) -> &str;
}

pub enum ResourceType {
    Food,
    Gold,
    Production,
}

pub fn calculate_output(base: f64, modifier: f64) -> f64 {
    base * modifier
}

// This is a comment
/* Multi-line
   comment */
pub mod economy;
pub mod military;

type ResourceMap = HashMap<String, f64>;
""")
    return str(f)


@pytest.fixture
def tmp_python_file(tmp_path):
    """Create a sample Python file."""
    f = tmp_path / "example.py"
    f.write_text('''
from dataclasses import dataclass
import os

class MyService:
    """A service that does things."""

    def process(self, item: str) -> bool:
        """Process an item."""
        return len(item) > 0

    def _internal(self):
        pass

def helper_function(x: int, y: int) -> int:
    """Add two numbers."""
    return x + y
''')
    return str(f)


@pytest.fixture
def tmp_ts_file(tmp_path):
    """Create a sample TypeScript file."""
    f = tmp_path / "component.tsx"
    f.write_text("""
import React from 'react';
import { useEffect } from 'react';

export interface Props {
    name: string;
    value: number;
}

export function MyComponent(props: Props) {
    return <div>{props.name}</div>;
}

export const DEFAULT_VALUE = 42;

type Handler = (event: Event) => void;
""")
    return str(f)


class TestRustSkeleton:
    def test_extracts_struct(self, tmp_rust_file):
        skeleton = _extract_rust_skeleton(tmp_rust_file)
        assert "pub struct Registry" in skeleton

    def test_extracts_impl(self, tmp_rust_file):
        skeleton = _extract_rust_skeleton(tmp_rust_file)
        assert "impl<T> Registry<T>" in skeleton

    def test_extracts_trait(self, tmp_rust_file):
        skeleton = _extract_rust_skeleton(tmp_rust_file)
        assert "pub trait Producible" in skeleton

    def test_extracts_enum(self, tmp_rust_file):
        skeleton = _extract_rust_skeleton(tmp_rust_file)
        assert "pub enum ResourceType" in skeleton

    def test_extracts_function(self, tmp_rust_file):
        skeleton = _extract_rust_skeleton(tmp_rust_file)
        assert "pub fn calculate_output" in skeleton

    def test_extracts_mod(self, tmp_rust_file):
        skeleton = _extract_rust_skeleton(tmp_rust_file)
        assert "pub mod economy" in skeleton

    def test_extracts_use(self, tmp_rust_file):
        skeleton = _extract_rust_skeleton(tmp_rust_file)
        assert "use std::collections::HashMap" in skeleton

    def test_strips_bodies(self, tmp_rust_file):
        skeleton = _extract_rust_skeleton(tmp_rust_file)
        # Should not contain implementation details
        assert "HashMap::new()" not in skeleton
        assert "self.count += 1" not in skeleton

    def test_skips_comments(self, tmp_rust_file):
        skeleton = _extract_rust_skeleton(tmp_rust_file)
        assert "This is a comment" not in skeleton


class TestPythonSkeleton:
    def test_extracts_class(self, tmp_python_file):
        skeleton = _extract_python_skeleton(tmp_python_file)
        assert "class MyService:" in skeleton

    def test_extracts_function(self, tmp_python_file):
        skeleton = _extract_python_skeleton(tmp_python_file)
        assert "def helper_function" in skeleton

    def test_extracts_imports(self, tmp_python_file):
        skeleton = _extract_python_skeleton(tmp_python_file)
        assert "from dataclasses import dataclass" in skeleton

    def test_includes_docstring(self, tmp_python_file):
        skeleton = _extract_python_skeleton(tmp_python_file)
        assert '"""A service that does things."""' in skeleton


class TestTypeScriptSkeleton:
    def test_extracts_interface(self, tmp_ts_file):
        skeleton = _extract_typescript_skeleton(tmp_ts_file)
        assert "export interface Props" in skeleton

    def test_extracts_function(self, tmp_ts_file):
        skeleton = _extract_typescript_skeleton(tmp_ts_file)
        assert "export function MyComponent" in skeleton

    def test_extracts_const(self, tmp_ts_file):
        skeleton = _extract_typescript_skeleton(tmp_ts_file)
        assert "export const DEFAULT_VALUE" in skeleton

    def test_extracts_imports(self, tmp_ts_file):
        skeleton = _extract_typescript_skeleton(tmp_ts_file)
        assert "import React" in skeleton


class TestGenerateRepoSkeleton:
    def test_generates_for_rust(self, tmp_rust_file):
        skeleton = generate_repo_skeleton([tmp_rust_file])
        assert "pub struct Registry" in skeleton
        assert "```" in skeleton  # formatted in code blocks

    def test_generates_for_multiple_files(self, tmp_rust_file, tmp_python_file):
        skeleton = generate_repo_skeleton([tmp_rust_file, tmp_python_file])
        assert "Registry" in skeleton
        assert "MyService" in skeleton

    def test_respects_token_budget(self, tmp_rust_file):
        # Very small budget should truncate
        skeleton = generate_repo_skeleton([tmp_rust_file], max_tokens=10)
        assert "truncated" in skeleton or len(skeleton) < 200

    def test_handles_missing_files(self):
        skeleton = generate_repo_skeleton(["/nonexistent/file.rs"])
        assert "no extractable content" in skeleton

    def test_handles_empty_list(self):
        skeleton = generate_repo_skeleton([])
        assert "no files" in skeleton
