package frc.robot.subsystems.shooter;

import edu.wpi.first.math.interpolation.InterpolatingDoubleTreeMap;

/**
 * Velocity compensation tables for shoot-on-move.
 * Apply these adjustments to base shot parameters when robot is moving.
 *
 * Usage:
 *   double vx = robotVelocityX;  // forward velocity
 *   double vy = robotVelocityY;  // lateral velocity
 *   double distance = getDistanceToTarget();
 *
 *   double yawAdjust = yawCompPerVy.get(distance) * vy;
 *   double pitchAdjust = pitchCompPerVx.get(distance) * vx;
 *   double rpmAdjust = rpmCompPerVx.get(distance) * vx;
 */
public class VelocityCompensation {

    // Yaw compensation per m/s of lateral velocity
    public static final InterpolatingDoubleTreeMap yawCompPerVy = new InterpolatingDoubleTreeMap();

    // Pitch compensation per m/s of forward velocity
    public static final InterpolatingDoubleTreeMap pitchCompPerVx = new InterpolatingDoubleTreeMap();

    // RPM compensation per m/s of forward velocity
    public static final InterpolatingDoubleTreeMap rpmCompPerVx = new InterpolatingDoubleTreeMap();

    static {
        yawCompPerVy.put(3.0, -2.2419);
        pitchCompPerVx.put(3.0, 1.3898);
        rpmCompPerVx.put(3.0, -17.37);

        yawCompPerVy.put(4.0, -7.0568);
        pitchCompPerVx.put(4.0, -2.3355);
        rpmCompPerVx.put(4.0, -66.53);

        yawCompPerVy.put(5.0, -8.8390);
        pitchCompPerVx.put(5.0, 0.6904);
        rpmCompPerVx.put(5.0, -148.56);

        yawCompPerVy.put(6.0, -3.3416);
        pitchCompPerVx.put(6.0, 3.1408);
        rpmCompPerVx.put(6.0, -151.20);

        yawCompPerVy.put(7.0, -4.6732);
        pitchCompPerVx.put(7.0, 2.4594);
        rpmCompPerVx.put(7.0, -167.25);

    }

    /**
     * Apply velocity compensation to base shot parameters.
     *
     * @param basePitch Base pitch from lookup table (degrees)
     * @param baseYaw Base yaw from lookup table (degrees)
     * @param baseRpm Base RPM from lookup table
     * @param distance Distance to target (meters)
     * @param robotVx Robot forward velocity (m/s, positive = toward target)
     * @param robotVy Robot lateral velocity (m/s, positive = left)
     * @return Compensated parameters [pitch, yaw, rpm]
     */
    public static double[] compensate(
        double basePitch, double baseYaw, double baseRpm,
        double distance, double robotVx, double robotVy
    ) {
        double pitchAdjust = pitchCompPerVx.get(distance) * robotVx;
        double yawAdjust = yawCompPerVy.get(distance) * robotVy;
        double rpmAdjust = rpmCompPerVx.get(distance) * robotVx;

        return new double[] {
            basePitch + pitchAdjust,
            baseYaw + yawAdjust,
            baseRpm + rpmAdjust
        };
    }
}
