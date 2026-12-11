#!/usr/bin/env python3

## Copyright (C) 2020 David Miguel Susano Pinto <carandraug@gmail.com>
## Copyright (C) 2020 Julio Mateos Langerak <julio.mateos-langerak@igh.cnrs.fr>
## Copyright (C) 2020 Mick Phillips <mick.phillips@gmail.com>
##
## This file is part of Microscope.
##
## Microscope is free software: you can redistribute it and/or modify
## it under the terms of the GNU General Public License as published by
## the Free Software Foundation, either version 3 of the License, or
## (at your option) any later version.
##
## Microscope is distributed in the hope that it will be useful,
## but WITHOUT ANY WARRANTY; without even the implied warranty of
## MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
## GNU General Public License for more details.
##
## You should have received a copy of the GNU General Public License
## along with Microscope.  If not, see <http://www.gnu.org/licenses/>.

"""This module provides support for Physik Instrumente stages."""

import logging
import threading
from typing import Mapping

import serial

import microscope.abc
from microscope import DeviceError, InitialiseError

_logger = logging.getLogger(__name__)

## TODO:  Test with hardware.

## Maps error codes to short descriptions. These appear to be the
# same for the Z piezo controller and the XY stage system, so we re-use them.
# Massively incomplete; just some common codes here. Check the manual
# for more information (errors codes start on page 195 of
# E-753_User_PZ193E100.pdf or page 202 of C-867_262_User_MS196E100.pdf).
_PI_ERROR = {
    1: "Syntax error",
    2: "Unknown command",
    3: "Command too long",
    4: "Error while scanning",
    5: "Can't move because servo is off or axis has no reference. Most likely the axis needs to be rehomed; remove the objective from its mount (or otherwise ensure no collision is possible with the sample holder, e.g. raise the Picomotors) and then do sendXYCommand('FRF'). Please know what you are doing before you try this.",
    7: "Position out of limits",
    8: "Velocity out of limits",
    10: "Controller was stopped by command",
    15: "Invalid axis",
    17: "Parameter out of range",
    23: "Invalid axis",
    24: "Incorrect number of parameters",
    25: "Invalid floating-point number",
    26: "Missing parameter",
    -1024: "Position error too large; servo automatically switched off",
}


class _PhysicInstrumenteConnection:
    """Connection to a Physik Instrumente stage."""
    def __init__(self, port: str, baud_rate: int, timeout: int):
        self._port = port
        self._baud_rate = baud_rate
        self._timeout = timeout
        self._lock = threading.Lock()
        self._conn = serial.Serial(port, baud_rate, timeout=timeout)

    def send_command(
        self, command, num_expected_lines=1, should_check_errors=True
    ):
        """Send a command to the PI stage controller, read the response and return it. If should_check_errors,
        and there is an error, return the error code.
        """
        with self._lock:
            self._conn.write(command + b"\n")
            response = self._get_response(num_expected_lines)
            if should_check_errors:
                self._conn.write(b"ERR?\n")
                if error := int(self._get_response(1).strip()):
                    raise DeviceError(
                        f"Error issuing command [{command.decode()}] to the XY stage controller: {error}"
                        f"{_PI_ERROR.get(error, f'Unknown error code [{error}]')}"
                    )
            return response

    def _get_response(self, num_expected_lines):
        """Read the response one character at a time in the hopes of avoiding having to
        wait for a timeout. We stop when we hit the right number of newlines.
        """
        # TODO: there must e a better way to do this
        response = b""
        num_lines = 0
        while True:
            output = self._conn.read(1)
            if output:
                response += output
                if output == b"\n":
                    num_lines += 1
                    if num_lines == num_expected_lines:
                        break
            else:
                # No output; must be done.
                break
        return response[:-1]  # remove the trailing \n



class _PhysikInstrumenteM687Axis(microscope.abc.StageAxis):
    """Axis of a Physik Instrumente M687 stage."""

    def __init__(self, device_conn: _PhysicInstrumenteConnection, axis: str):
        super().__init__()
        self._device_conn = device_conn
        self._axis = axis
        self._min_limit = None
        self._max_limit = None
        self._get_soft_limits()

    def _get_soft_limits(self):
        """Get the limits defined in the controller"""
        min_lim = self._device_conn.send_command(
            f"TMN? {self._axis}".encode(), 1, False
        ).decode().strip().split("=")[1]
        self._min_limit = float(min_lim)

        max_lim = self._device_conn.send_command(
            f"TMX? {self._axis}".encode(), 1, False
        ).decode().strip().split("=")[1]
        self._max_limit = float(max_lim)

    def move_by(self, delta: float) -> None:
        self._device_conn.send_command(
            f"MVR {self._axis} {delta}".encode()
        )

    def move_to(self, pos: float) -> None:
        self._device_conn.send_command(
            f"MOV {self._axis} {pos}".encode()
        )

    @property
    def position(self) -> float:
        """Position of the axis in stage coordinates."""
        cur_pos = self._device_conn.send_command(
            f"POS? {self._axis}".encode(),
            1,
            False
        ).decode().strip().split("=")[1]

        return float(cur_pos)

    def do_enable(self) -> None:
        self._device_conn.send_command(f"SVO {self._axis} 1".encode())
        if not self.is_referenced():
            self._device_conn.send_command(f"FRF {self._axis}".encode())

        if not self.is_referenced():
            error = self._device_conn.send_command(b"ERR?", 1, False).decode()
            if error != "0":
                raise RuntimeError(
                    f"Error {error} while enabling axis {self._axis}."
                    f"{_PI_ERROR.get(error, f"Unknown error code {error}")}"
                )

    def do_disable(self) -> None:
        self._device_conn.send_command(f"SVO {self._axis} 0".encode())

    def is_referenced(self) -> bool:
        response = self._device_conn.send_command(f"FRF? {self._axis}".encode(), 1, False).decode()

        return response.split("=")[1] == "1"

    @property
    def limits(self) -> microscope.AxisLimits:
        return microscope.AxisLimits(lower=self._min_limit, upper=self._max_limit)


class PhysikInstrumenteM687(microscope.abc.Stage):
    """Physik Instrumente (PI) M687 XY stage.

    This stage takes as mandatory elements the serial port and baud rate.
    Optional configuration elements are
    """

    def __init__(
        self,
        port: str,
        baud_rate: int,
        timeout: int=10,
        swap_axes: bool=False,
        flip_0: bool=False,
        flip_1: bool=False,
    ):
        super().__init__()
        self._device_conn = _PhysicInstrumenteConnection(port, baud_rate, timeout)
        if swap_axes:
            self._axis_mapper = {
                "x": _PhysikInstrumenteM687Axis(self._device_conn, "2"),
                "y": _PhysikInstrumenteM687Axis(self._device_conn, "1"),
            }
        else:
            self._axis_mapper = {
                "x": _PhysikInstrumenteM687Axis(self._device_conn, "1"),
                "y": _PhysikInstrumenteM687Axis(self._device_conn, "2"),
            }
        self.axis_sign_mapper = {
            "x": -1 if flip_0 else 1,
            "y": -1 if flip_1 else 1,
        }
        ## Cached copy of the stage's position.
        self.position_cache = (None, None)
        ## Target positions for movement in X and Y, or None if that axis is
        # not moving.
        self.motion_targets = [None, None]

    @property
    def axes(self):
        return self._axis_mapper

    def may_move_on_enable(self) -> bool:
        referenced = [a.is_referenced() for a in self._axis_mapper.values()]

        return not all(referenced)

    def _do_enable(self):
        for axis in self._axis_mapper.values():
            axis.do_enable()

        return True

    def _do_disable(self):
        for axis in self._axis_mapper.values():
            axis.do_disable()

    def _do_shutdown(self) -> None:
        pass

    # def on_abort(self, *args):
    #     """Halt XY motion when the user aborts.
    #
    #     Note we can't control Z motion here because the piezo is under the
    #     DSP's control.
    #     """
    #     self.send_xy_command(b"HLT")

    def move_by(self, delta: Mapping[str, float]) -> None:
        for axis, d in delta.items():
            self._axis_mapper[axis].move_by(d)

    def move_to(self, position: Mapping[str, float]) -> None:
        for axis, pos in position.items():
            self._axis_mapper[axis].move_to(pos)
