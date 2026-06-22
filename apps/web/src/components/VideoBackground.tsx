import { forwardRef } from "react";

type VideoBackgroundProps = {
  className?: string;
  /** Image URL shown when the <video> has no stream (e.g. mock mode = static avatar). */
  posterUrl?: string;
};

export const VideoBackground = forwardRef<HTMLVideoElement, VideoBackgroundProps>(
  ({ className, posterUrl }, ref) => (
    <video
      ref={ref}
      className={className ?? "absolute inset-0 h-full w-full object-contain"}
      autoPlay
      playsInline
      poster={posterUrl}
    />
  ),
);

VideoBackground.displayName = "VideoBackground";
