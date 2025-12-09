import { memo } from 'react';

export const Background = memo(function Background() {
  return (
    <div className="bg-animation">
      <div className="bg-grid" />
      <div className="floating-orb orb-1" />
      <div className="floating-orb orb-2" />
    </div>
  );
});
