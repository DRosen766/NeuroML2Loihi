"""Tests for Parser base class and ParseError exception."""

import tempfile
from pathlib import Path

import pytest

from neuroml2loihi.exceptions import ParseError
from neuroml2loihi.parsers import Parser


class TestParseError:
    """Test suite for ParseError exception."""

    def test_parse_error_is_exception(self):
        """Test that ParseError is a proper exception class."""
        assert issubclass(ParseError, Exception)

    def test_parse_error_can_be_raised(self):
        """Test that ParseError can be raised with a message."""
        with pytest.raises(ParseError, match="test error message"):
            raise ParseError("test error message")

    def test_parse_error_can_be_caught(self):
        """Test that ParseError can be caught as a specific exception."""
        caught = False
        try:
            raise ParseError("parsing failed")
        except ParseError as e:
            caught = True
            error_msg = str(e)
        except Exception:
            pytest.fail("ParseError should be caught specifically")

        assert caught, "ParseError was not caught"
        assert error_msg == "parsing failed"

    def test_parse_error_inherits_from_base_error(self):
        """Test that ParseError inherits from NeuroML2LoihiError."""
        from neuroml2loihi.exceptions import NeuroML2LoihiError

        assert issubclass(ParseError, NeuroML2LoihiError)


class TestParserAbstract:
    """Test suite for Parser abstract base class."""

    def test_parser_is_abstract(self):
        """Test that Parser cannot be instantiated directly."""
        with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".xml") as f:
            f.write("<test>data</test>")
            temp_file = f.name

        try:
            # Parser is abstract and should not be instantiable
            with pytest.raises(TypeError, match="Can't instantiate abstract class"):
                Parser(temp_file)
        finally:
            Path(temp_file).unlink()

    def test_concrete_parser_must_implement_parse(self):
        """Test that concrete Parser subclasses must implement parse()."""

        # Create a concrete class without implementing parse()
        class IncompleteParser(Parser):
            pass

        with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".xml") as f:
            f.write("<test>data</test>")
            temp_file = f.name

        try:
            with pytest.raises(TypeError, match="Can't instantiate abstract class"):
                IncompleteParser(temp_file)
        finally:
            Path(temp_file).unlink()


class TestParserInit:
    """Test suite for Parser initialization and file path validation."""

    def test_parser_init_with_valid_file(self):
        """Test Parser initialization with a valid file path."""

        # Create a concrete parser for testing
        class ConcreteParser(Parser):
            def parse(self):
                return {}

        with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".xml") as f:
            f.write("<test>data</test>")
            temp_file = f.name

        try:
            parser = ConcreteParser(temp_file)
            assert parser.file_path == Path(temp_file)
            assert parser.file_path.exists()
        finally:
            Path(temp_file).unlink()

    def test_parser_init_with_path_object(self):
        """Test Parser initialization with a Path object."""

        class ConcreteParser(Parser):
            def parse(self):
                return {}

        with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".xml") as f:
            f.write("<test>data</test>")
            temp_file = Path(f.name)

        try:
            parser = ConcreteParser(temp_file)
            assert parser.file_path == temp_file
            assert parser.file_path.exists()
        finally:
            temp_file.unlink()

    def test_parser_init_with_nonexistent_file(self):
        """Test Parser initialization raises FileNotFoundError for missing file."""

        class ConcreteParser(Parser):
            def parse(self):
                return {}

        # Use platform-independent temporary directory
        nonexistent_file = (
            Path(tempfile.gettempdir()) / "this_file_does_not_exist_12345.xml"
        )

        with pytest.raises(FileNotFoundError, match="Input file not found"):
            ConcreteParser(nonexistent_file)

    def test_parser_stores_file_path_as_path_object(self):
        """Test that Parser stores file_path as a Path object."""

        class ConcreteParser(Parser):
            def parse(self):
                return {}

        with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".xml") as f:
            f.write("<test>data</test>")
            temp_file = f.name

        try:
            parser = ConcreteParser(temp_file)
            assert isinstance(parser.file_path, Path)
        finally:
            Path(temp_file).unlink()


class TestConcreteParserImplementation:
    """Test suite for concrete Parser implementation behavior."""

    def test_concrete_parser_can_implement_parse(self):
        """Test that a concrete parser can implement parse() successfully."""

        class WorkingParser(Parser):
            def parse(self):
                return {"status": "parsed", "file": str(self.file_path)}

        with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".xml") as f:
            f.write("<test>data</test>")
            temp_file = f.name

        try:
            parser = WorkingParser(temp_file)
            result = parser.parse()
            assert result["status"] == "parsed"
            assert result["file"] == temp_file
        finally:
            Path(temp_file).unlink()

    def test_concrete_parser_can_raise_parse_error(self):
        """Test that concrete parsers can raise ParseError in parse()."""

        class FailingParser(Parser):
            def parse(self):
                raise ParseError("Failed to parse file")

        with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".xml") as f:
            f.write("<invalid>")
            temp_file = f.name

        try:
            parser = FailingParser(temp_file)
            with pytest.raises(ParseError, match="Failed to parse file"):
                parser.parse()
        finally:
            Path(temp_file).unlink()

    def test_parser_has_parse_method_signature(self):
        """Test that Parser defines parse() as an abstract method."""
        # Check that parse is marked as abstract
        assert hasattr(Parser, "parse")
        assert hasattr(Parser.parse, "__isabstractmethod__")
        assert Parser.parse.__isabstractmethod__ is True
