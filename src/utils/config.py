"""Configuration management module"""

import os
import yaml
from typing import Dict, Any
from pathlib import Path


class Config:
    """Configuration class for managing training parameters"""

    def __init__(self, config_dict: Dict[str, Any] = None):
        """Initialize configuration from dictionary"""
        self.config = config_dict or {}

    @classmethod
    def from_yaml(cls, yaml_path: str) -> 'Config':
        """Load configuration from YAML file"""
        yaml_path = Path(yaml_path)
        if not yaml_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {yaml_path}")

        with open(yaml_path, 'r', encoding='utf-8') as f:
            config_dict = yaml.safe_load(f)

        return cls(config_dict)

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'Config':
        """Create configuration from dictionary"""
        return cls(config_dict)

    def get(self, key: str, default: Any = None) -> Any:
        """Get configuration value by key (supports nested keys with dots)"""
        keys = key.split('.')
        value = self.config

        for k in keys:
            if isinstance(value, dict):
                value = value.get(k)
                if value is None:
                    return default
            else:
                return default

        return value

    def set(self, key: str, value: Any) -> None:
        """Set configuration value by key (supports nested keys with dots)"""
        keys = key.split('.')
        config = self.config

        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]

        config[keys[-1]] = value

    def __getattr__(self, name: str) -> Any:
        """Access configuration values as attributes"""
        if name.startswith('_'):
            raise AttributeError(f"'{self.__class__.__name__}' has no attribute '{name}'")

        value = self.config.get(name)
        if isinstance(value, dict):
            return Config(value)
        return value

    def __setattr__(self, name: str, value: Any) -> None:
        """Set configuration values as attributes"""
        if name == 'config':
            super().__setattr__(name, value)
        else:
            self.config[name] = value

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary"""
        return self.config

    def to_yaml(self, save_path: str) -> None:
        """Save configuration to YAML file"""
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        with open(save_path, 'w', encoding='utf-8') as f:
            yaml.dump(self.config, f, default_flow_style=False, allow_unicode=True)

    def update(self, other: Dict[str, Any]) -> None:
        """Update configuration with another dictionary"""
        def update_dict(d, u):
            for k, v in u.items():
                if isinstance(v, dict):
                    d[k] = update_dict(d.get(k, {}), v)
                else:
                    d[k] = v
            return d

        update_dict(self.config, other)

    def __repr__(self) -> str:
        """String representation of configuration"""
        return f"Config({self.config})"


def load_config(config_path: str = None, default_config_path: str = None) -> Config:
    """Load configuration from file or use default"""
    if config_path and os.path.exists(config_path):
        return Config.from_yaml(config_path)
    elif default_config_path and os.path.exists(default_config_path):
        return Config.from_yaml(default_config_path)
    else:
        # Return empty config
        return Config({})
