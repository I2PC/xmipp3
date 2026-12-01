#***************************************************************************
# Authors:     Oier Lauzirika Zarrabeitia (oierlauzi@bizkaia.eu)
#
# This program is free software; you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation; either version 2 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program; if not, write to the Free Software
# Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA
# 02111-1307  USA
#
#  All comments concerning this program package may be sent to the
#  e-mail address 'xmipp@cnb.csic.es'
# ***************************************************************************

function(write_bashrc BASHRC_PATH XMIPP_HOME INSTALL_CONDA_DEPS)

    if(CMAKE_PREFIX_PATH)
        set(PREFIX_LIB_PATH ${CMAKE_PREFIX_PATH}/lib)
    endif()

    set(XMIPP3_CONDA_LIB_PATH "")

    if(INSTALL_CONDA_DEPS STREQUAL "ON")
        execute_process(
            COMMAND conda info --base
            OUTPUT_VARIABLE CONDA_BASE
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET
        )

        if(CONDA_BASE)
            set(XMIPP3_CONDA_LIB_PATH "${CONDA_BASE}/envs/xmipp3/lib")
        endif()
    endif()

    string(TIMESTAMP NOW)

    configure_file(
        ${CMAKE_CURRENT_FUNCTION_LIST_DIR}/xmipp.bashrc.in
        ${BASHRC_PATH}
    )

endfunction()