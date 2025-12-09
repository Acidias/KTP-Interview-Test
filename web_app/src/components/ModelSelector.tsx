'use client';

import { memo, useCallback, useMemo } from 'react';
import Select, { StylesConfig } from 'react-select';
import type { ModelConfig } from '@/types';

interface ModelSelectorProps {
  config: ModelConfig;
  onChange: (config: ModelConfig) => void;
  isLoading: boolean;
}

interface OptionType {
  value: string;
  label: string;
}

interface GroupedOption {
  label: string;
  options: OptionType[];
}

const modelOptions: GroupedOption[] = [
  {
    label: 'Tiny (~5-10K params)',
    options: [
      { value: 'tiny_base', label: 'Tiny Base' },
      { value: 'tiny_se', label: 'Tiny SE' },
    ],
  },
  {
    label: 'Minimal (~66K params)',
    options: [
      { value: 'minimal_base', label: 'Minimal Base' },
      { value: 'minimal_residual', label: 'Minimal Residual' },
      { value: 'minimal_se', label: 'Minimal SE' },
    ],
  },
  {
    label: 'Advanced (~200K params)',
    options: [
      { value: 'advanced_base', label: 'Advanced Base' },
      { value: 'advanced_residual', label: 'Advanced Residual' },
      { value: 'advanced_se', label: 'Advanced SE' },
    ],
  },
];

const selectStyles: StylesConfig<OptionType, false, GroupedOption> = {
  control: (base, state) => ({
    ...base,
    backgroundColor: '#fff',
    borderColor: state.isFocused ? '#0d6efd' : '#dee2e6',
    borderRadius: '4px',
    minHeight: '38px',
    boxShadow: state.isFocused ? '0 0 0 2px rgba(13, 110, 253, 0.15)' : 'none',
    '&:hover': {
      borderColor: '#0d6efd',
    },
  }),
  menu: (base) => ({
    ...base,
    zIndex: 9999,
    backgroundColor: '#fff',
    border: '1px solid #dee2e6',
    borderRadius: '4px',
    boxShadow: '0 4px 12px rgba(0,0,0,0.15)',
  }),
  menuPortal: (base) => ({
    ...base,
    zIndex: 9999,
  }),
  option: (base, state) => ({
    ...base,
    backgroundColor: state.isSelected ? '#0d6efd' : state.isFocused ? '#f8f9fa' : '#fff',
    color: state.isSelected ? '#fff' : '#212529',
    padding: '8px 12px',
    cursor: 'pointer',
    '&:active': {
      backgroundColor: '#0d6efd',
    },
  }),
  group: (base) => ({
    ...base,
    paddingTop: 0,
    paddingBottom: 0,
  }),
  groupHeading: (base) => ({
    ...base,
    fontSize: '0.75rem',
    fontWeight: 600,
    color: '#6c757d',
    textTransform: 'uppercase',
    padding: '8px 12px 4px',
    marginBottom: 0,
  }),
  singleValue: (base) => ({
    ...base,
    color: '#212529',
  }),
  placeholder: (base) => ({
    ...base,
    color: '#6c757d',
  }),
  indicatorSeparator: () => ({
    display: 'none',
  }),
  dropdownIndicator: (base) => ({
    ...base,
    color: '#6c757d',
    padding: '6px',
    '&:hover': {
      color: '#212529',
    },
  }),
};

export const ModelSelector = memo(function ModelSelector({ config, onChange, isLoading }: ModelSelectorProps) {
  const selectedOption = useMemo(() => {
    for (const group of modelOptions) {
      const found = group.options.find(opt => opt.value === config.model);
      if (found) return found;
    }
    return null;
  }, [config.model]);

  const handleModelChange = useCallback((option: OptionType | null) => {
    if (option) {
      onChange({ ...config, model: option.value });
    }
  }, [config, onChange]);

  const handleFrames32 = useCallback(() => {
    if (config.frames !== 32) onChange({ ...config, frames: 32 });
  }, [config, onChange]);

  const handleFrames64 = useCallback(() => {
    if (config.frames !== 64) onChange({ ...config, frames: 64 });
  }, [config, onChange]);

  const handleNormalizeTrue = useCallback(() => {
    if (!config.normalize) onChange({ ...config, normalize: true });
  }, [config, onChange]);

  const handleNormalizeFalse = useCallback(() => {
    if (config.normalize) onChange({ ...config, normalize: false });
  }, [config, onChange]);

  return (
    <div className="model-selection">
      {isLoading && <div className="loading-overlay"><div className="spinner" /></div>}

      <div className="select-group">
        <label className="select-label">Architecture</label>
        <Select<OptionType, false, GroupedOption>
          value={selectedOption}
          onChange={handleModelChange}
          options={modelOptions}
          styles={selectStyles}
          isDisabled={isLoading}
          isSearchable={false}
          menuPortalTarget={typeof document !== 'undefined' ? document.body : null}
          menuPosition="fixed"
        />
      </div>

      <div className="select-group">
        <label className="select-label">Frame Count</label>
        <div className="toggle-group">
          <button
            className={`toggle-btn ${config.frames === 32 ? 'active' : ''}`}
            onClick={handleFrames32}
            disabled={isLoading}
          >
            32 frames
          </button>
          <button
            className={`toggle-btn ${config.frames === 64 ? 'active' : ''}`}
            onClick={handleFrames64}
            disabled={isLoading}
          >
            64 frames
          </button>
        </div>
      </div>

      <div className="select-group">
        <label className="select-label">Normalization</label>
        <div className="toggle-group">
          <button
            className={`toggle-btn ${config.normalize ? 'active' : ''}`}
            onClick={handleNormalizeTrue}
            disabled={isLoading}
          >
            Yes
          </button>
          <button
            className={`toggle-btn ${!config.normalize ? 'active' : ''}`}
            onClick={handleNormalizeFalse}
            disabled={isLoading}
          >
            No
          </button>
        </div>
      </div>

    </div>
  );
});
